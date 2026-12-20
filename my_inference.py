import os

import numpy as np

os.environ.setdefault('HF_HUB_CACHE', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints', 'hf_cache'))
import shutil
import warnings
import argparse
from pathlib import Path
import torch
import yaml
warnings.simplefilter('ignore')

# load packages
import random
from modules.commons import *
import time
from Remix.auger import echo_then_reverb_save
import torchaudio
import librosa
from modules.commons import str2bool
from mm4 import adjust_f0_semitones, preprocess_voice_conversion
from hf_utils import load_custom_model_from_hf
from demo.runtime import resolve_device, inference_context

########## tools ##########
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")

def crossfade(chunk1, chunk2, overlap):
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    if len(chunk2) < overlap:
        chunk2[:overlap] = chunk2[:overlap] * fade_in[:len(chunk2)] + (chunk1[-overlap:] * fade_out)[:len(chunk2)]
    else:
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return chunk2

def load_models_api(args, device=torch.device("cuda")):
    device = resolve_device(device)
    dit_checkpoint_path = args.checkpoint
    print(f'load model from {dit_checkpoint_path}')
    dit_config_path = args.config
    print(f'load config from {dit_config_path}')
    # f0 extractor
    from modules.rmvpe import RMVPE

    model_path = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)

    f0_extractor = RMVPE(model_path, is_half=False, device=device)
    f0_fn = f0_extractor.infer_from_audio

    config = yaml.safe_load(open(dit_config_path, "r"))
    model_params = recursive_munch(config["model_params"])
    model_params.dit_type = 'DiT'
    model = build_model(model_params, stage="DiT")
    hop_length = config["preprocess_params"]["spect_params"]["hop_length"]
    sr = config["preprocess_params"]["sr"]

    # Load checkpoints
    model, _, _, _ = load_checkpoint(
        model,
        None,
        dit_checkpoint_path,
        load_only_params=True,
        ignore_modules=[],
        is_distributed=False,
    )

    for key in model:
        model[key].eval()
        model[key].to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

    # Load additional modules
    from modules.campplus.DTDNN import CAMPPlus

    campplus_ckpt_path = load_custom_model_from_hf(
        "funasr/campplus", "campplus_cn_common.bin", config_filename=None
    )

    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
    campplus_model.eval()
    campplus_model.to(device)

    vocoder_type = model_params.vocoder.type

    if vocoder_type == 'bigvgan':
        from modules.bigvgan import bigvgan
        bigvgan_name = model_params.vocoder.name

        bigvgan_model = bigvgan.BigVGAN.from_pretrained(bigvgan_name, use_cuda_kernel=False)

        #bigvgan_cache is not defined, and hence causing not defined error
        #bigvgan_model = bigvgan.BigVGAN.from_pretrained(bigvgan_cache, use_cuda_kernel=False) 

        # remove weight norm in the model and set to eval mode
        bigvgan_model.remove_weight_norm()
        bigvgan_model = bigvgan_model.eval().to(device)
        vocoder_fn = bigvgan_model
    else:
        raise ValueError(f"Unknown vocoder type: {vocoder_type}")

    speech_tokenizer_type = model_params.speech_tokenizer.type
    if speech_tokenizer_type == 'whisper':
        # whisper
        from transformers import AutoFeatureExtractor, WhisperModel
        whisper_name = model_params.speech_tokenizer.name

        whisper_dtype = torch.float16 if device.type == "cuda" else torch.float32
        whisper_model = WhisperModel.from_pretrained(whisper_name, torch_dtype=whisper_dtype).to(device)
        del whisper_model.decoder
        whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_name)

        def semantic_fn(waves_16k):
            ori_inputs = whisper_feature_extractor([waves_16k.squeeze(0).cpu().numpy()],
                                                   sampling_rate=16000,
                                                   return_tensors="pt",
                                                   return_attention_mask=True)
            ori_input_features = whisper_model._mask_input_features(
                ori_inputs.input_features, attention_mask=ori_inputs.attention_mask).to(device)
            with torch.no_grad():
                ori_outputs = whisper_model.encoder(
                    ori_input_features.to(whisper_model.encoder.dtype),
                    head_mask=None,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
            S_ori = ori_outputs.last_hidden_state.to(torch.float32)
            S_ori = S_ori[:, :waves_16k.size(-1) // 320 + 1]
            return S_ori
    else:
        raise ValueError(f"Unknown speech tokenizer type: {speech_tokenizer_type}")
    # Generate mel spectrograms
    mel_fn_args = {
        "n_fft": config['preprocess_params']['spect_params']['n_fft'],
        "win_size": config['preprocess_params']['spect_params']['win_length'],
        "hop_size": config['preprocess_params']['spect_params']['hop_length'],
        "num_mels": config['preprocess_params']['spect_params']['n_mels'],
        "sampling_rate": sr,
        "fmin": config['preprocess_params']['spect_params'].get('fmin', 0),
        "fmax": None if config['preprocess_params']['spect_params'].get('fmax', "None") == "None" else 8000,
        "center": False
    }
    from modules.audio import mel_spectrogram

    to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)

    return (
        model,
        semantic_fn,
        f0_fn,
        vocoder_fn,
        campplus_model,
        to_mel,
        mel_fn_args,
    )


def _align_source_f0(f0, mel_frames, hop_length, sample_rate, min_hz):
    """Sample the 10 ms source F0 at the acoustic frames' actual centers."""
    frames = torch.arange(mel_frames, device=f0.device, dtype=torch.float32)
    previous = torch.nn.functional.interpolate(f0[:, None], size=mel_frames, mode="nearest")[:, 0]
    # The mel window is padded by half of (n_fft - hop_length) on both sides.
    positions = ((frames + 0.5) * hop_length * 100 / sample_rate).clamp(max=f0.size(1) - 1)
    left = positions.floor().long()
    right = (left + 1).clamp(max=f0.size(1) - 1)
    left_hz, right_hz = f0[:, left], f0[:, right]
    log_left, log_right = left_hz.clamp_min(1).log(), right_hz.clamp_min(1).log()
    max_step = np.log(2) / 6
    continuous = ((previous >= min_hz) & (left_hz >= min_hz) & (right_hz >= min_hz)
                  & ((log_right - log_left).abs() <= max_step)
                  & ((log_left - previous.clamp_min(1).log()).abs() <= max_step))
    weight = (positions - left).to(dtype=f0.dtype)
    interpolated = torch.where(left_hz == right_hz, left_hz, log_left.lerp(log_right, weight).exp())
    return torch.where(continuous, interpolated, previous)


@torch.no_grad()
def run_inference(
    args, model_bundle, device=torch.device("cuda"), pitch_shift_callback=None, *,
    source_f0_transform=None, source_f0_observer=None, register_repair_observer=None,
    target_style_transform=None, source_condition_transform=None,
    repair_observer=None,
):
    device = resolve_device(device)
    if getattr(args, "song", False):
        from copy import copy
        import json
        import uuid
        import soundfile as sf
        from modules.song_mix import SR, separate, remix
        if args.length_adjust != 1 or getattr(args, "accompany", None):
            raise ValueError("带伴奏输入要求原始时长，请关闭外部伴奏。")
        voice, backing, info = separate(args.source, device, getattr(args, "separation", "auto"))
        folder = Path(args.output) / args.expname / ("song_" + uuid.uuid4().hex[:10])
        folder.mkdir(parents=True)
        sf.write(folder / "source.wav", voice, SR, subtype="FLOAT")
        sf.write(folder / "backing.wav", backing, SR, subtype="FLOAT")
        inner = copy(args)
        inner.song, inner.source = False, str(folder / "source.wav")
        if inner.semi_tone_shift is None:
            inner.semi_tone_shift = 0
        info["semitones"] = inner.semi_tone_shift
        inner.output, inner.expname = str(folder), "vocals"
        def generate(seed=None):
            if seed is not None:
                torch.manual_seed(seed)
                inner.expname = f"take_{seed}"
            converted = run_inference(inner, model_bundle, device, pitch_shift_callback,
                source_f0_transform=source_f0_transform, source_f0_observer=source_f0_observer,
                register_repair_observer=register_repair_observer, target_style_transform=target_style_transform,
                source_condition_transform=source_condition_transform, repair_observer=repair_observer)
            take, rate = sf.read(converted, dtype="float32")
            if rate != SR or take.ndim != 1:
                raise ValueError("需要 44.1 kHz 单声道换声结果。")
            return take
        if getattr(args, "pitch_choice", False):
            from modules.pitch_choice import choose_take
            wave, info["pitch_choice"] = choose_take(voice, inner.semi_tone_shift, args.take_seed, generate)
            (folder / "vocals").mkdir()
            sf.write(folder / "vocals/selected.wav", wave, SR, subtype="FLOAT")
        else:
            wave = generate()
        db = getattr(args, "vocal_db", 0)
        dynamic = not getattr(args, "static_mix", False)
        room = getattr(args, "room", 0) / 100
        mixed = remix(wave, backing, info["original_vocal_rms"], db, voice if dynamic else None, room)
        info.update(dynamic=dynamic, room=room)
        scale = min(1.0, 0.95 / max(float(np.abs(mixed).max()), 1e-8))
        sf.write(folder / "song.wav", mixed * scale, SR, subtype="PCM_24")
        info.update(source=str(args.source), reference=str(args.target), vocal_db=db, scale=scale)
        (folder / "settings.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print("Converted song:", folder / "song.wav")
        return str(folder / "song.wav")
    dit_config_path = args.config
    config = yaml.safe_load(open(dit_config_path, "r"))

    # use_style_residual
    use_style_residual = config['model_params']['length_regulator'].get('use_style_residual',False)

    model, semantic_fn, f0_fn, vocoder_fn, campplus_model, mel_fn, mel_fn_args = model_bundle
    fp16 = args.fp16
    sr = mel_fn_args['sampling_rate']
    f0_condition = args.f0_condition
    forch_pitch_shift = args.semi_tone_shift

    source = args.source

    target_name = args.target
    print(source, target_name)
    diffusion_steps = args.diffusion_steps
    length_adjust = args.length_adjust
    inference_cfg_rate = args.inference_cfg_rate
    exp_path = os.path.join(args.output , args.expname)
    source_audio = librosa.load(source, sr=sr)[0]
    ref_audio = librosa.load(target_name, sr=sr)[0]


    sr = 22050 if not f0_condition else 44100
    hop_length = 256 if not f0_condition else 512
    max_context_window = sr // hop_length * 30
    overlap_frame_len = 16
    overlap_wave_len = overlap_frame_len * hop_length


    # Process audio
    source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(device)
    ref_audio = torch.tensor(ref_audio[:sr * 25]).unsqueeze(0).float().to(device)

    time_vc_start = time.time()
    # Resample
    converted_waves_16k = torchaudio.functional.resample(source_audio, sr, 16000)
    # if source audio less than 30 seconds, whisper can handle in one forward
    if converted_waves_16k.size(-1) <= 16000 * 30:
        S_alt = semantic_fn(converted_waves_16k)
    else:
        overlapping_time = 5  # 5 seconds
        S_alt_list = []
        buffer = None
        traversed_time = 0
        while traversed_time < converted_waves_16k.size(-1):
            if buffer is None:
                chunk = converted_waves_16k[:, traversed_time:traversed_time + 16000 * 30]
            else:
                chunk = torch.cat(
                    [buffer, converted_waves_16k[:, traversed_time:traversed_time + 16000 * (30 - overlapping_time)]],
                    dim=-1)
            S_chunk = semantic_fn(chunk)
            if traversed_time == 0:
                S_alt_list.append(S_chunk)
            else:
                S_alt_list.append(S_chunk[:, 50 * overlapping_time:])
            buffer = chunk[:, -16000 * overlapping_time:]
            traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - 16000 * overlapping_time
        S_alt = torch.cat(S_alt_list, dim=1)

    ori_waves_16k = torchaudio.functional.resample(ref_audio, sr, 16000)
    S_ori = semantic_fn(ori_waves_16k)


    mel = mel_fn(source_audio.float())
    mel2 = mel_fn(ref_audio.float())

    target_lengths = torch.LongTensor([int(mel.size(2) * length_adjust)]).to(mel.device)
    target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)

    feat2 = torchaudio.compliance.kaldi.fbank(ori_waves_16k,
                                              num_mel_bins=80,
                                              dither=0,
                                              sample_frequency=16000)
    feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
    style2 = campplus_model(feat2.unsqueeze(0))
    source_style = target_style_transform(style2) if target_style_transform is not None else style2

    proposed_f0 = None
    check_register = False
    try_alignment = False
    repair_high = f0_condition and getattr(args, "repair_high", False)
    if f0_condition:
        F0_ori = f0_fn(ori_waves_16k[0], thred=0.03)
        F0_alt = f0_fn(converted_waves_16k[0], thred=0.03)
        if source_f0_transform is not None:
            F0_alt = source_f0_transform(F0_alt)
        if repair_high:
            if length_adjust != 1.0:
                raise ValueError("High F0 repair requires the original timing")
            from modules.high_f0_repair import (
                MIN_EXTENDED_REGISTER_HZ, MIN_REGISTER_HZ, MIN_REGISTER_RUN, fast_high_pitch_frames,
                prefer_aligned_pitch, register_mask, repair_high_f0,
            )

            source_samples = converted_waves_16k[0].cpu().numpy()
            source_pitch = F0_alt
            candidates = repair_high_f0(source_samples, source_pitch)
            if np.any(candidates != F0_alt):
                proposed_f0 = torch.from_numpy(candidates)[None]

        F0_ori = torch.from_numpy(F0_ori).to(device)[None]
        F0_alt = torch.from_numpy(F0_alt).to(device)[None]

        voiced_F0_ori = F0_ori[F0_ori > 1]
        voiced_F0_alt = F0_alt[F0_alt > 1]

        # Keep unvoiced F0 at zero for the length regulator's voiced mask.
        shifted_f0_alt, pitch_shift = preprocess_voice_conversion(
            voiced_f0_ori=voiced_F0_ori,
            voiced_f0_alt=voiced_F0_alt,
            shifted_f0_alt=F0_alt,
            enable_adaptive=True,
            max_shift_semitones=24,
            forch_pitch_shift=forch_pitch_shift,
        )
        print(f'automatic pitch shift {pitch_shift} semi tones')
        if pitch_shift_callback is not None:
            pitch_shift_callback(float(pitch_shift))
        if repair_high:
            original_condition = shifted_f0_alt[0].cpu().numpy()
            check_register = np.count_nonzero(register_mask(
                source_pitch, original_condition, minimum_hz=MIN_EXTENDED_REGISTER_HZ,
            )) >= MIN_REGISTER_RUN
            try_alignment = np.count_nonzero(fast_high_pitch_frames(original_condition)) >= 12
    else:
        F0_ori = None
        shifted_f0_alt = None

    def synthesize(condition_f0, noise_chunks, contrast_f0=None, *, align_f0=False):
        acoustic_f0 = condition_f0
        if align_f0:
            acoustic_f0 = _align_source_f0(
                condition_f0, mel.size(2), mel_fn_args["hop_size"], mel_fn_args["sampling_rate"], MIN_REGISTER_HZ,
            )
        # Length regulation
        cond, _, codes, commitment_loss, codebook_loss, style_cond = model.length_regulator(S_alt, ylens=target_lengths,
                                                                                           n_quantizers=3,
                                                                                           f0=acoustic_f0, style=source_style, return_style_residual=True)
        if contrast_f0 is not None:
            acoustic_contrast = contrast_f0
            if align_f0:
                acoustic_contrast = _align_source_f0(
                    contrast_f0, mel.size(2), mel_fn_args["hop_size"], mel_fn_args["sampling_rate"], MIN_REGISTER_HZ,
                )
            lower_cond = model.length_regulator(
                S_alt, ylens=target_lengths, n_quantizers=3, f0=acoustic_contrast,
                style=source_style, return_style_residual=True,
            )[0]
            mask = (acoustic_contrast != acoustic_f0).float()[:, None]
            mask = torch.nn.functional.interpolate(mask, size=cond.size(1), mode='nearest').transpose(1, 2)
            cond = cond + 0.75 * mask * (cond - lower_cond)
        if source_condition_transform is not None:
            cond = source_condition_transform(cond, mel)
        prompt_condition, _, codes, commitment_loss, codebook_loss, style_prompt = model.length_regulator(S_ori,
                                                                                           ylens=target2_lengths,
                                                                                           n_quantizers=3,
                                                                                           f0=F0_ori, style=style2, return_style_residual=True)

        max_source_window = max_context_window - mel2.size(2)
        # split source condition (cond) into chunks
        processed_frames = 0
        generated_wave_chunks = []
        chunk_index = 0
        # generate chunk by chunk and stream the output
        while processed_frames < cond.size(1):
            chunk_cond = cond[:, processed_frames:processed_frames + max_source_window]
            is_last_chunk = processed_frames + max_source_window >= cond.size(1)
            cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)
            # use_style_residual
            if use_style_residual:
                chunk_style_cond = style_cond[:, processed_frames:processed_frames + max_source_window]
                cat_style_cond = torch.cat([style_prompt, chunk_style_cond], dim=1)
            else:
                cat_style_cond=None
            with inference_context(device, getattr(args, "inference_dtype", torch.float16 if fp16 else torch.float32)):
                initial_noise = None
                if noise_chunks is not None:
                    if chunk_index == len(noise_chunks):
                        noise_chunks.append(model.cfm.sample_noise(cat_condition))
                    initial_noise = noise_chunks[chunk_index]
                # Voice Conversion
                vc_target = model.cfm.inference(cat_condition,
                                                           torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
                                                           mel2, source_style, None, diffusion_steps,
                                                           inference_cfg_rate=inference_cfg_rate, style_r=cat_style_cond,
                                                           initial_noise=initial_noise)
                chunk_index += 1

                vc_target = vc_target[:, :, mel2.size(-1):]
            vc_wave = vocoder_fn(vc_target.float()).squeeze()
            vc_wave = vc_wave[None, :]
            if processed_frames == 0:
                if is_last_chunk:
                    output_wave = vc_wave[0].cpu().numpy()
                    generated_wave_chunks.append(output_wave)
                    break
                output_wave = vc_wave[0, :-overlap_wave_len].cpu().numpy()
                generated_wave_chunks.append(output_wave)
                previous_chunk = vc_wave[0, -overlap_wave_len:]
                processed_frames += vc_target.size(2) - overlap_frame_len
            elif is_last_chunk:
                output_wave = crossfade(previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len)
                generated_wave_chunks.append(output_wave)
                processed_frames += vc_target.size(2) - overlap_frame_len
                break
            else:
                output_wave = crossfade(previous_chunk.cpu().numpy(), vc_wave[0, :-overlap_wave_len].cpu().numpy(),
                                        overlap_wave_len)
                generated_wave_chunks.append(output_wave)
                previous_chunk = vc_wave[0, -overlap_wave_len:]
                processed_frames += vc_target.size(2) - overlap_frame_len
        return torch.tensor(np.concatenate(generated_wave_chunks))[None, :].float()

    def measure(wave):
        samples = torchaudio.functional.resample(wave[0], sr, 16000).numpy()
        return samples, f0_fn(samples, thred=0.03)

    noise_chunks = [] if proposed_f0 is not None or check_register or try_alignment else None

    def render_variant(align_f0):
        condition_f0 = shifted_f0_alt
        vc_wave = synthesize(condition_f0, noise_chunks, align_f0=align_f0)
        changed = 0
        if noise_chunks is not None:
            baseline_samples, baseline_pitch = measure(vc_wave)
        if proposed_f0 is not None:
            from modules.high_f0_repair import select_output_repairs, verify_output_repair

            original_f0 = condition_f0[0].cpu().numpy()
            proposed = adjust_f0_semitones(proposed_f0, pitch_shift)[0].numpy()

            accepted = select_output_repairs(baseline_samples, baseline_pitch, original_f0, proposed)
            accepted_count = np.count_nonzero(accepted != original_f0)
            print(f"High F0 repair: {np.count_nonzero(proposed != original_f0)} proposed, "
                  f"{accepted_count} confirmed by baseline output")
            if accepted_count:
                condition = torch.from_numpy(accepted).to(device)[None]
                repaired_wave = synthesize(condition, noise_chunks, align_f0=align_f0)
                repaired_samples, repaired_pitch = measure(repaired_wave)
                if verify_output_repair(repaired_samples, baseline_pitch, repaired_pitch, original_f0, accepted):
                    vc_wave = repaired_wave
                    condition_f0 = condition
                    baseline_samples, baseline_pitch = repaired_samples, repaired_pitch
                    changed = accepted_count
                else:
                    print("High F0 repair: output verification kept the baseline")

        register_repairs = []
        if check_register:
            from modules.high_f0_repair import (
                MIN_REGISTER_GUIDANCE_RUN, blend_register_repairs, select_register_repairs,
                shift_sustained_register_octaves, suppress_lower_octave, verify_register_repairs,
            )

            condition = condition_f0[0].cpu().numpy()

            def integrate(candidate, spans, *, independent=False):
                # A rejected fade must not discard a separate, successful region.
                for _ in range(2):
                    if not spans:
                        break
                    mixed = blend_register_repairs(vc_wave[0].numpy(), candidate, sr, spans)
                    mixed_wave = torch.from_numpy(mixed)[None]
                    samples, pitch = measure(mixed_wave)
                    verified = verify_register_repairs(samples, pitch, condition, spans, require_pyin=independent)
                    if verified == spans:
                        if independent and verify_register_repairs(samples, pitch, condition, register_repairs) != register_repairs:
                            break
                        return mixed_wave, verified
                    spans = verified
                return vc_wave, []

            spans = select_register_repairs(source_samples, baseline_samples, source_pitch, condition, baseline_pitch)
            guidance_spans = [(start, end) for start, end in spans if end - start >= MIN_REGISTER_GUIDANCE_RUN]
            if guidance_spans:
                contrast_f0 = condition_f0.clone()
                for start, end in guidance_spans:
                    contrast_f0[:, start:end] *= 0.5
                stronger_wave = synthesize(condition_f0, noise_chunks, contrast_f0=contrast_f0, align_f0=align_f0)
                stronger_samples, stronger_pitch = measure(stronger_wave)
                verified = verify_register_repairs(stronger_samples, stronger_pitch, condition, guidance_spans)
                vc_wave, register_repairs = integrate(stronger_wave[0].numpy(), verified)
            remaining = [span for span in spans if span not in register_repairs]
            if remaining:
                filtered = suppress_lower_octave(vc_wave[0].numpy(), baseline_pitch, sr, remaining)
                vc_wave, recovered = integrate(filtered, remaining)
                register_repairs = sorted(register_repairs + recovered)
            pending = [span for span in guidance_spans if span not in register_repairs]
            if pending:
                current_samples, _ = measure(vc_wave)
                shifted, verified = shift_sustained_register_octaves(vc_wave[0].numpy(), current_samples, condition, sr, pending)
                vc_wave, recovered = integrate(shifted, verified, independent=True)
                register_repairs = sorted(register_repairs + recovered)
        return vc_wave, condition_f0, changed, register_repairs

    selected = render_variant(False)
    kept = []
    keep_aligned = False
    contour_spans, low_spans, bias_spans, periodic_spans, release_spans, vibrato_spans = [], [], [], [], [], []
    protected = None
    source_pyin = None
    if try_alignment:
        from modules.high_f0_repair import (
            blend_register_repairs, blend_turn_refinements, estimate_local_pyin, measure_alignment_pyin,
            select_turn_refinements, select_turn_repairs, verify_turn_repairs,
        )

        aligned = render_variant(True)
        original_measurement, aligned_measurement = measure(selected[0]), measure(aligned[0])
        pyin = measure_alignment_pyin(source_samples, original_condition, pitch_shift, original_measurement, aligned_measurement)
        keep_aligned = prefer_aligned_pitch(
            source_samples, original_condition, pitch_shift, original_measurement, aligned_measurement, pyin=pyin,
        )
        alternative = aligned
        before_f0, after_f0 = original_measurement[1], aligned_measurement[1]
        source_pyin, before_pyin, after_pyin = pyin
        if keep_aligned:
            selected, alternative = aligned, selected
            before_f0, after_f0 = after_f0, before_f0
            before_pyin, after_pyin = after_pyin, before_pyin
        print("High F0 timeline:", "selected frame-center alignment" if keep_aligned else "kept original timing")

        before_wave = selected[0][0].numpy()
        alternative_wave = alternative[0][0].numpy()
        if before_wave.shape == alternative_wave.shape:
            protected = (
                (selected[1][0].cpu().numpy() != original_condition)
                | (alternative[1][0].cpu().numpy() != original_condition)
            )
            for start, end in selected[3] + alternative[3]:
                protected[start:end] = True
            reference, spans = select_turn_repairs(
                source_pyin, original_condition, before_f0, before_pyin, after_f0, after_pyin, protected,
            )

            def integrate_turns(wave, f0, pyin, spans, *, refined=False):
                blend = blend_turn_refinements if refined else blend_register_repairs
                for _ in range(2):
                    if not spans:
                        break
                    mixed = blend(wave, alternative_wave, sr, spans)
                    mixed_wave = torch.from_numpy(mixed)[None]
                    verified = verify_turn_repairs(
                        reference, wave, mixed, f0, pyin, measure(mixed_wave), sr, spans, refined=refined,
                    )
                    if verified == spans:
                        return mixed_wave, verified
                    spans = verified
                return torch.from_numpy(wave)[None], []

            turn_wave, kept = integrate_turns(before_wave, before_f0, before_pyin, spans)
            for start, end in kept:
                protected[max(0, start - 4):end + 4] = True
            refinements = select_turn_refinements(reference, before_f0, before_pyin, after_f0, after_pyin, protected)
            if refinements:
                if kept:
                    samples, before_f0 = measure(turn_wave)
                    before_pyin = estimate_local_pyin(samples, 0, len(reference))
                turn_wave, refined = integrate_turns(turn_wave[0].numpy(), before_f0, before_pyin, refinements, refined=True)
                kept += refined
            if kept:
                selected = (turn_wave, *selected[1:])
                print("High F0 turns: kept", ", ".join(f"{start / 100:.2f}-{end / 100:.2f}s" for start, end in sorted(kept)))

    if repair_high:
        from modules.high_f0_repair import REGISTER_FADE_FRAMES, refine_short_octave_releases
        from modules.periodic_pitch import refine_periodic_gestures
        from modules.turn_contour import refine_turn_contour, refine_turn_extensions
        from modules.vibrato_repair import refine_sustained_vibrato

        contour_protection = selected[1][0].cpu().numpy() != original_condition
        if protected is not None:
            contour_protection |= protected
        for start, end in selected[3] + kept:
            contour_protection[max(0, start - 4):end + 4] = True

        def measure_wave(wave):
            return measure(torch.from_numpy(wave)[None])

        contour_wave, contour_spans = refine_turn_contour(
            selected[0][0].numpy(), sr, source_samples, original_condition, pitch_shift, contour_protection,
            measure_wave, source_pyin=source_pyin,
        )
        for start, end in contour_spans:
            contour_protection[max(0, start - 4):end + 4] = True
        contour_wave, low_spans, bias_spans = refine_turn_extensions(
            contour_wave, sr, source_samples, original_condition, pitch_shift, contour_protection,
            measure_wave, source_pyin=source_pyin,
        )
        if contour_spans or low_spans or bias_spans:
            selected = (torch.from_numpy(contour_wave)[None], *selected[1:])
        if contour_spans:
            print("Pitch contour: kept", ", ".join(f"{start / 100:.2f}-{end / 100:.2f}s" for start, end in contour_spans))
        if low_spans:
            print("Low pitch contour: kept", ", ".join(f"{start / 100:.2f}-{end / 100:.2f}s" for start, end in low_spans))
        if bias_spans:
            print("Pitch bias: kept", ", ".join(f"{start / 100:.2f}-{end / 100:.2f}s" for start, end in bias_spans))

        for start, end in low_spans + bias_spans:
            contour_protection[max(0, start - 4):end + 4] = True
        for start, end in getattr(args, "protected_breath_spans", getattr(args, "breath_spans", ())):
            contour_protection[max(0, int(start * 100) - 4):int(end * 100) + 5] = True
        periodic_wave, periodic_spans = refine_periodic_gestures(
            selected[0][0].numpy(), sr, source_samples, original_condition, pitch_shift, contour_protection,
            measure_wave, source_pyin=source_pyin,
        )
        if periodic_spans:
            selected = (torch.from_numpy(periodic_wave)[None], *selected[1:])
            print("Pitch-synchronous: kept", ", ".join(f"{a / 100:.2f}-{b / 100:.2f}s" for a, b in periodic_spans))

        release_protection = selected[1][0].cpu().numpy() != original_condition
        fade = REGISTER_FADE_FRAMES
        for start, end in selected[3] + kept + contour_spans + low_spans + bias_spans + periodic_spans:
            release_protection[max(0, start - fade):end + fade] = True
        for start, end in getattr(args, "protected_breath_spans", getattr(args, "breath_spans", ())):
            release_protection[max(0, int(start * 100) - fade):int(end * 100) + fade + 1] = True
        release_wave, release_spans = refine_short_octave_releases(
            selected[0][0].numpy(), sr, source_samples, source_pitch, original_condition, release_protection, measure_wave,
        )
        if release_spans:
            selected = (torch.from_numpy(release_wave)[None], selected[1], selected[2], sorted(selected[3] + release_spans))
            print("High F0 note release: kept", ", ".join(f"{a / 100:.2f}-{b / 100:.2f}s" for a, b in release_spans))

        vibrato_protection = selected[1][0].cpu().numpy() != original_condition
        for start, end in selected[3] + kept:
            vibrato_protection[max(0, start - fade):end + fade] = True
        for start, end in getattr(args, "protected_breath_spans", getattr(args, "breath_spans", ())):
            vibrato_protection[max(0, int(start * 100) - fade):int(end * 100) + fade + 1] = True
        vibrato_wave, vibrato_spans = refine_sustained_vibrato(
            selected[0][0].numpy(), sr, source_samples, original_condition, pitch_shift, vibrato_protection,
            measure_wave, source_pyin=source_pyin, earlier_contour=release_protection,
        )
        if vibrato_spans:
            selected = (torch.from_numpy(vibrato_wave)[None], *selected[1:])
            print("Sustained vibrato: kept", ", ".join(f"{a / 100:.2f}-{b / 100:.2f}s" for a, b in vibrato_spans))

    vc_wave, shifted_f0_alt, changed, register_repairs = selected
    breath_spans = getattr(args, "breath_spans", ())
    if breath_spans:
        from modules.breath_repair import recover_breath_gain

        if length_adjust != 1.0:
            raise ValueError("Breath recovery requires the original timing")
        restored, breaths = recover_breath_gain(source_audio[0].cpu().numpy(), vc_wave[0].numpy(), sr, breath_spans)
        if breaths:
            vc_wave = torch.from_numpy(restored)[None]
            print("Breath gain: kept", ", ".join(f"{a:.2f}-{b:.2f}s +{db:.1f}dB" for a, b, db in breaths))
    if register_repairs:
        print(f"High F0 recovery restored {sum(end - start for start, end in register_repairs)} output frames")

    if register_repair_observer is not None:
        register_repair_observer(register_repairs)
    if repair_observer is not None:
        repair_observer({
            "source_f0_changed_frames": int(changed), "frame_center_alignment": bool(keep_aligned),
            "applied_spans_seconds": {name: [[float(a)/100, float(b)/100] for a, b in spans]
                for name, spans in (("register", register_repairs), ("high_turns", kept),
                    ("turn_contour", contour_spans), ("low_contour", low_spans), ("pitch_bias", bias_spans),
                    ("periodic", periodic_spans), ("note_release", release_spans), ("vibrato", vibrato_spans))},
        })
    if shifted_f0_alt is not None:
        if getattr(args, "repair_high", False):
            print(f"High F0 repair changed {changed} frames")
        if source_f0_observer is not None:
            source_f0_observer(shifted_f0_alt[0].cpu().numpy().copy())

    time_vc_end = time.time()
    print(f"RTF: {(time_vc_end - time_vc_start) / vc_wave.size(-1) * sr}")
    os.makedirs(exp_path, exist_ok=True)
    src_name = os.path.basename(source).split(".")[0]
    tgt_name = os.path.basename(target_name).split(".")[0]
    if hasattr(args, "uuid"):
        vc_name = f'{src_name}_{tgt_name}_' + args.uuid + '.wav'
    else:
        vc_name = f"{tgt_name}_{src_name}_{pitch_shift}.wav"
    output_path = os.path.join(exp_path, vc_name)
    torchaudio.save(output_path, vc_wave.cpu(), sr)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str)
    parser.add_argument("--target", type=str)
    parser.add_argument("--diffusion-steps", type=int, default=30)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/YingMusic-SVC/YingMusic-SVC-full.pt", help="Path to the checkpoint file")
    parser.add_argument("--expname", type=str, default="example")
    parser.add_argument("--cuda", type=str, default="0")
    parser.add_argument("--fp16", type=str, default="True")
    parser.add_argument("--accompany", type=str)
    parser.add_argument("--song", action="store_true", help="Separate a mixed song, convert vocals and remix")
    parser.add_argument("--pitch-choice", action="store_true", help="Rank three song takes by active vocal pitch")
    parser.add_argument("--take-seed", type=int, default=42, help="First seed for --song --pitch-choice")
    parser.add_argument("--separation", choices=["auto", "raw", "calibrated", "neural", "roformer", "adaptive", "guarded"], default="auto")
    parser.add_argument("--static-mix", action="store_true", help="Disable vocal envelope tracking and high pass")
    parser.add_argument("--room", type=int, choices=range(21), default=0, help="Short vocal reverb, 0-20 percent")
    parser.add_argument("--vocal-db", type=float, default=0, help="Relative vocal level in song mode, ±12 dB")
    parser.add_argument("--config", type=str, default="configs/YingMusic-SVC.yml")
    parser.add_argument("--repair-high", action="store_true", help="Repair verified octave drops and local pitch contours")
    breath_input = parser.add_mutually_exclusive_group()
    breath_input.add_argument("--breath-labels", help="GTSinger word JSON with explicit <AP> inhalation labels")
    breath_input.add_argument("--breath-sidecar", action="store_true", help="Read the matching .json next to the source WAV")
    parser.add_argument("--semi-tone-shift", type=int, help="Fixed pitch shift in semitones (default: automatic)")
    parser.add_argument("--device", default=None, help="auto、cpu 或 cuda:0；默认优先 CUDA，不可用时使用 CPU")
    args = parser.parse_args()
    if args.breath_sidecar:
        if not args.source:
            parser.error("--breath-sidecar requires --source")
        label_path = Path(args.source).with_suffix(".json")
        if not label_path.is_file():
            parser.error(f"Missing source breath annotation at {label_path}. Use --breath-labels to supply its location.")
        args.breath_labels = str(label_path)
    if args.breath_labels:
        from modules.breath_repair import read_breath_labels

        try:
            args.breath_spans = read_breath_labels(args.breath_labels)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    args.cuda = resolve_device(args.device if args.device is not None else f"cuda:{args.cuda}")
    args.fp16 = str2bool(args.fp16) and args.cuda.type == "cuda"
    if args.fp16:
        print('Start fp16 to accelerate inference！')

    args.length_adjust = 1.0
    args.inference_cfg_rate = 0.7
    args.f0_condition = True
    args.output = './outputs'
    os.makedirs(args.output, exist_ok=True)

    models = load_models_api(args, device=args.cuda)
    vc = run_inference(args, models, device=args.cuda)
    if args.accompany:
        vc_t = vc.split('/')
        a,b = '/'.join(vc_t[:-1]), vc_t[-1]
        os.makedirs(a + '/accompany', exist_ok=True)
        op = a + '/accompany/'+b
        echo_then_reverb_save(vc,op,args.accompany)
