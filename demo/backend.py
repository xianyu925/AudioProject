"""Lazy, serialized SVC with a fixed converted baseline per browser session."""
from collections import OrderedDict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
import time
import uuid
import zipfile

import numpy as np
import soundfile as sf
import torch
import torchaudio

from demo.audio_tools import SR, digest, read_audio, render_pair, write_pcm
from demo.vendor.pitch_utils import (CHECKPOINT, CONFIG, load_bundle,
    extract, seed_all, shift_f0)
from demo.vendor.adapter import EnergyAdapter, mel_energy_db
from demo.breathy import BREATHY
from demo.styles import STYLE_BANK,DEFAULT_STYLE,inject_style,read_style_bank
from demo.runtime import resolve_device, inference_context, precision_label
from modules.song_mix import separate, remix

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT/"demo/assets/energy_adapter.pt"
BASE_CONTROL = (0, False, 0.0, "均匀", 0.0, None)


@dataclass
class Session:
    identifier: str
    source: dict
    reference: dict
    base_shift: float
    steps: int
    seed: int
    fingerprints: tuple
    directory: Path
    metadata: dict
    waves: dict = field(default_factory=dict)
    repair_details: dict = field(default_factory=dict)
    pitch_views: dict = field(default_factory=dict)
    current: tuple = BASE_CONTROL
    backing: np.ndarray | None = None
    guide: np.ndarray | None = None
    scale: float = 1.0
    touched: float = field(default_factory=time.monotonic)


class StudioEngine:
    def __init__(self, device="auto", output_dir=None):
        self.device = resolve_device(device)
        self.output_dir = Path(output_dir or ROOT/"demo/outputs")
        self.bundle = None
        self.adapter = None
        self.style_directions = None
        self.lock = threading.RLock()
        self.sessions = OrderedDict()
        self.max_sessions = 6
        self._weights_hash = None

    def models(self):
        if self.bundle is None:
            if not CHECKPOINT.is_file():
                raise FileNotFoundError("未找到主模型，请按 README 的“模型准备”下载到 checkpoints/YingMusic-SVC/YingMusic-SVC-full.pt。")
            torch.set_num_threads(4)
            self.bundle = load_bundle(self.device)
        return self.bundle

    def energy_model(self):
        if self.adapter is None:
            if not ADAPTER.is_file():
                raise ValueError("未找到已训练的 EnergyAdapter 权重。")
            ckpt = torch.load(ADAPTER, map_location="cpu", weights_only=True)
            self._weights_hash = self._weights_hash or digest(CHECKPOINT)
            if ckpt["base_checkpoint_sha256"] != self._weights_hash:
                raise ValueError("EnergyAdapter 与当前主模型权重不匹配。")
            self.adapter = EnergyAdapter(**ckpt["adapter_args"]).to(self.device).eval().requires_grad_(False)
            self.adapter.load_state_dict(ckpt["adapter"])
        return self.adapter

    def style_direction(self,identifier):
        if self.style_directions is None:
            directions,payload = read_style_bank()
            self._weights_hash = self._weights_hash or digest(CHECKPOINT)
            if (payload["base_checkpoint_sha256"] != self._weights_hash
                    or payload["config_sha256"] != digest(CONFIG)):
                raise ValueError("风格方向与当前 SVC 模型或配置不匹配。")
            from hf_utils import load_custom_model_from_hf
            camp = load_custom_model_from_hf("funasr/campplus","campplus_cn_common.bin",None)
            if payload["campplus_sha256"] != digest(camp):
                raise ValueError("风格方向与当前音色编码器不匹配。")
            self.style_directions = {key:value[None].to(self.device) for key,value in directions.items()}
        return self.style_directions[identifier]

    @torch.inference_mode()
    def features(self, wave):
        """Whisper chunks overlap by 5 s for inputs longer than 30 s."""
        bundle = self.models()
        if len(wave) <= 30*SR:
            feat = extract(torch.from_numpy(wave), bundle, self.device)
        else:
            w = torch.from_numpy(wave)[None].to(self.device)
            w16 = torchaudio.functional.resample(w, SR, 16000)
            semantics = []
            start = 0
            while start < w16.shape[-1]:
                piece = w16[:, start:start+30*16000]
                sem = bundle[1](piece)
                semantics.append(sem if start == 0 else sem[:, 250:])
                if start+30*16000 >= w16.shape[-1]:
                    break
                start += 25*16000
            feat = {"wave": w, "mel": bundle[5](w),
                "semantic": torch.cat(semantics, dim=1),
                "f0": torch.from_numpy(bundle[2](w16[0], thred=0.03)).float().to(self.device)[None]}
        return {k:v.detach().cpu() for k,v in feat.items() if k != "wave"}

    @torch.inference_mode()
    def synthesize(self, session, semitones, enabled, energy_db, pattern, style_alpha=0.0, style_id=None,
                   repair_high=False, repair_breath=False, breath_labels=None):
        if repair_high:
            from demo.repairs import synthesize_repaired
            wave, details = synthesize_repaired(self, session, semitones, enabled, energy_db,
                                                pattern, style_alpha, style_id, breath_labels if repair_breath else None)
            session.repair_details[session.current] = details
        else:
            wave = self._synthesize_original(session, semitones, enabled, energy_db, pattern, style_alpha, style_id)
        if repair_breath:
            from demo.repairs import restore_breaths
            wave, details = restore_breaths(session, wave, breath_labels)
            session.repair_details.setdefault(session.current, {}).update(details)
        return wave

    @torch.inference_mode()
    def _synthesize_original(self, session, semitones, enabled, energy_db, pattern, style_alpha=0.0, style_id=None):
        bundle = self.models()
        model, _, _, vocoder, _, _, _ = bundle
        src = {k:v.to(self.device) for k,v in session.source.items()}
        ref = {k:v.to(self.device) for k,v in session.reference.items()}
        f0 = shift_f0(src["f0"], session.base_shift+semitones)
        style = (inject_style(ref["style"],self.style_direction(style_id),style_alpha)
                 if style_alpha else ref["style"])
        def condition(feat, value, voice_style):
            mu, _, _, _, _, residual = model.length_regulator(
                feat["semantic"], ylens=torch.tensor([feat["mel"].shape[-1]], device=self.device),
                f0=value, style=voice_style, return_style_residual=True)
            return mu, residual
        cond, residual = condition(src, f0, style)
        prompt, prompt_residual = condition(ref, ref["f0"], ref["style"])
        if enabled and abs(energy_db) > 0:
            energy = mel_energy_db(src["mel"])
            t = torch.linspace(0, 1, energy.shape[-1], device=self.device)
            envelope = {"均匀": torch.ones_like(t), "渐强": t*t*(3-2*t),
                        "渐弱": 1-t*t*(3-2*t)}[pattern]
            edit = (energy_db*envelope)[None]
            cond = cond+self.energy_model()(energy, edit)
        # Keep source+reference within the original <=30 s CFM context.
        prompt_frames = ref["mel"].shape[-1]
        chunk_frames = int(29*SR/512)-prompt_frames
        if chunk_frames < 64:
            raise ValueError("目标参考过长，请使用较短的参考片段。")
        overlap_frames = 16
        crossfade_samples = overlap_frames*512
        seed_all(session.seed)
        output = None
        position = 0
        while position < cond.shape[1]:
            end = min(position+chunk_frames, cond.shape[1])
            mu = torch.cat([prompt,cond[:,position:end]], dim=1)
            style_r = torch.cat([prompt_residual,residual[:,position:end]], dim=1)
            with inference_context(self.device):
                mel = model.cfm.inference(mu, torch.tensor([mu.shape[1]], device=self.device),
                    ref["mel"], style, None, session.steps, inference_cfg_rate=0.7, style_r=style_r)
            wave = vocoder(mel[:,:,prompt_frames:].float()).reshape(-1).float().cpu().numpy()
            if not np.isfinite(wave).all() or not np.any(wave):
                raise ValueError("模型生成了无效音频，请更换输入后重试。")
            if output is None:
                output = wave
            else:
                n = min(crossfade_samples,len(wave),len(output))
                fade = np.sin(np.linspace(0,np.pi/2,n))**2
                blend = output[-n:]*(1-fade)+wave[:n]*fade
                output = np.concatenate([output[:-n],blend,wave[n:]])
            if end == cond.shape[1]:
                break
            position = end-overlap_frames
        return output.astype(np.float32)

    def _get(self, identifier, source=None, reference=None):
        session = self.sessions.get(identifier)
        if session is None or time.monotonic()-session.touched > 3600:
            raise ValueError("请先生成转换基准；长时间闲置后需重新生成。")
        if source is not None and (digest(source),digest(reference)) != session.fingerprints:
            raise ValueError("输入音频已变化，请重新生成转换基准。")
        session.touched = time.monotonic()
        self.sessions.move_to_end(identifier)
        return session

    def _render(self, session, gain_db):
        key = session.current
        baseline, edited = session.waves[BASE_CONTROL], session.waves[key]
        if session.backing is not None:
            rms = session.metadata["original_vocal_rms"]
            db = session.metadata["vocal_db"]
            room = session.metadata["room"]
            baseline = remix(baseline, session.backing, rms, db, session.guide, room)
            edited = remix(edited, session.backing, rms, db, session.guide, room)
        baseline, edited, session.scale = render_pair(baseline, edited, float(gain_db), session.scale)
        # New immutable files stop old browser players changing under each other.
        dest = session.directory/("preview_"+uuid.uuid4().hex[:10])
        base_file = write_pcm(dest/"baseline.wav",baseline)
        output_file = write_pcm(dest/"controlled.wav",edited)
        s, enabled, energy, pattern, style_alpha, style_id = key[:6]
        repair_high, repair_breath = key[6:8] if len(key) > 6 else (False, False)
        style_meta=read_style_bank()[1]["styles"][style_id] if style_id else None
        breathy_alpha=style_alpha if style_id==DEFAULT_STYLE else 0.0
        metadata = {**session.metadata,"extra_semitones":s,"total_semitones":session.base_shift+s,
            "energy_adapter":enabled,"energy_target_db":energy,"energy_pattern":pattern,
            "style_id":style_id,"style_label":style_meta["label"] if style_meta else None,
            "style_alpha":style_alpha,"style_comparison":style_meta["kind"] if style_meta else None,
            "style_bank_sha256":digest(STYLE_BANK) if style_id else None,
            "breathy_alpha":breathy_alpha,"breathy_direction_sha256":digest(BREATHY) if breathy_alpha else None,
            "output_gain_db":float(gain_db),"common_preview_scale":session.scale,
            "preview_sha256":digest(output_file),"preview_peak":float(np.max(np.abs(edited))),
            "pitch_method":"F0-conditioned resynthesis; relative to fixed converted baseline",
            "repair_high_and_turns":repair_high,"repair_breath":repair_breath,
            "repair_details":session.repair_details.get(key, {}),
            "volume_method":"scalar output gain; common headroom on both compared clips"}
        settings_file = dest/"settings.json"
        settings_file.write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n")
        detail = (f"当前试听：基准 {session.base_shift:+.0f} 半音 → 额外 {s:+d} 半音；"
            f"输出音量 {gain_db:+.1f} dB。")
        if session.backing is not None:
            detail += f" {session.metadata['separator']} 已回混伴奏。F0 报告使用独立人声。"
        if enabled and energy:
            detail += f" EnergyAdapter：{pattern} {energy:+.1f} dB 目标（实际响应可能不同）。"
        if style_id:
            detail += f" 风格：{style_meta['label']}，α={style_alpha:g}。"
        if repair_high:
            detail += " 已运行音高与转音修复；具体触发情况见参数文件。"
        if repair_breath:
            count = len(session.repair_details.get(key, {}).get("breath_applied_spans_s_db", []))
            detail += f" 呼吸声：按已核对标注实际恢复 {count} 处。"
        if abs(s) >= 7 or abs(session.base_shift+s) > 24:
            detail += " 大幅移调可能出现音色漂移或音高跟随下降。"
        return base_file,output_file,str(settings_file),detail

    def create(self, source, reference, auto=True, steps=30, seed=2026, song=False,
               vocal_db=0, separation="auto", dynamic=True, room=0, pitch_choice=False):
        with self.lock:
            if int(steps) not in (20,30,50,80):
                raise ValueError("请选择界面提供的生成步数。")
            if not 0 <= int(seed) <= 2**31-1:
                raise ValueError("随机种子需在 0 至 2147483647 之间。")
            backing = None
            info = {"song": bool(song)}
            if song:
                if not np.isfinite(vocal_db) or abs(vocal_db) > 12:
                    raise ValueError("人声相对增益范围为 ±12 dB。")
                wave, backing, separation_info = separate(source, self.device, separation, max_seconds=120)
                info.update(separation_info, vocal_db=float(vocal_db), dynamic=bool(dynamic), room=float(room))
            else:
                wave = read_audio(source,max_seconds=120)
            ref_wave = read_audio(reference,seconds=5)
            fsrc, fref = self.features(wave), self.features(ref_wave)
            if "style" not in fref:
                raise ValueError("目标参考需为短片段。")
            src_voiced,ref_voiced = fsrc["f0"][fsrc["f0"]>1],fref["f0"][fref["f0"]>1]
            if len(src_voiced) < 10 or len(ref_voiced) < 10:
                raise ValueError("源音频和目标参考都需要清晰的有声演唱，当前检测到的有效音高太少。")
            base_shift = 0.0
            if auto:
                from mm4 import preprocess_voice_conversion
                _,base_shift = preprocess_voice_conversion(ref_voiced,src_voiced,fsrc["f0"].clone(),
                    enable_adaptive=True,max_shift_semitones=24,forch_pitch_shift=None)
            identifier = uuid.uuid4().hex
            directory = self.output_dir/identifier
            directory.mkdir(parents=True)
            sf.write(directory/"source.wav",wave,SR,subtype="FLOAT")
            if backing is not None:
                sf.write(directory/"backing.wav", backing, SR, subtype="FLOAT")
            sf.write(directory/"reference.wav",ref_wave,SR,subtype="FLOAT")
            fingerprints = (digest(source),digest(reference))
            meta = {"session":identifier,"source_sha256":fingerprints[0],"reference_sha256":fingerprints[1],
                "source_duration_s":len(wave)/SR,"reference_used_seconds":len(ref_wave)/SR,
                "automatic_octave":bool(auto),"baseline_shift_semitones":float(base_shift),
                "steps":int(steps),"seed":int(seed),"cfg":0.7,"sample_rate":SR,
                "checkpoint":str(CHECKPOINT.relative_to(ROOT)),"device":str(self.device),"precision":precision_label(self.device)}
            session = Session(identifier,fsrc,fref,float(base_shift),int(steps),int(seed),
                fingerprints,directory,{**meta, **info},backing=backing,
                guide=wave if song and dynamic else None)
            if song and pitch_choice:
                from modules.pitch_choice import choose_take
                def generate(candidate):
                    session.seed = candidate
                    take = self.synthesize(session,0,False,0,"均匀")
                    if candidate == int(seed):
                        sf.write(directory/"first_raw.wav",take,SR,subtype="FLOAT")
                    return take
                baseline, choice = choose_take(wave, session.base_shift, int(seed), generate)
                session.seed = choice["selected_seed"]
                session.metadata.update(pitch_choice=choice, seed=session.seed, requested_seed=int(seed))
            else:
                baseline = self.synthesize(session,0,False,0,"均匀")
            session.waves[session.current] = baseline
            sf.write(directory/"baseline_raw.wav",baseline,SR,subtype="FLOAT")
            self.sessions[identifier] = session
            while len(self.sessions) > self.max_sessions:
                self.sessions.popitem(last=False)
            return identifier,*self._render(session,0)

    def apply(self, identifier, source, reference, semitones, enabled, energy_db, pattern, gain_db, style_alpha=0.0, style_id=DEFAULT_STYLE,
              repair_high=False, repair_breath=False, breath_labels=None):
        with self.lock:
            s = int(semitones)
            if not np.isfinite(semitones) or s != semitones or not -12 <= s <= 12:
                raise ValueError("额外移调需为 −12 至 +12 的整数半音。")
            if not np.isfinite(energy_db) or not -6 <= energy_db <= 6 or pattern not in ("均匀","渐强","渐弱"):
                raise ValueError("力度目标需在 −6 至 +6 dB 之间。")
            if not np.isfinite(style_alpha) or not 0 <= style_alpha <= 6:
                raise ValueError("风格强度 α 需在 0 至 6 之间。")
            if style_id not in read_style_bank()[0]:
                raise ValueError("请选择提供的风格。")
            session = self._get(identifier,source,reference)
            if repair_breath:
                if not breath_labels:
                    raise ValueError("请上传与源音频对应、已核对过的 <AP> 呼吸区间 JSON。")
                from modules.breath_repair import read_breath_labels
                if not read_breath_labels(breath_labels):
                    raise ValueError("呼吸标注没有 <AP> 区间。")
            # Zero energy edits collapse to the exact, cached baseline.
            enabled = bool(enabled) and float(energy_db) != 0
            key = (s,enabled,float(energy_db) if enabled else 0.0,pattern if enabled else "均匀",float(style_alpha),style_id if style_alpha else None)
            if repair_high or repair_breath:
                key += (bool(repair_high), bool(repair_breath), digest(breath_labels) if repair_breath else None)
            if key not in session.waves:
                previous = session.current
                session.current = key
                try:
                    wave = self.synthesize(session,*key[:6],repair_high=repair_high,
                        repair_breath=repair_breath,breath_labels=breath_labels)
                except Exception:
                    session.current = previous
                    session.repair_details.pop(key, None)
                    raise
                sf.write(session.directory/("edit_"+uuid.uuid4().hex[:10]+"_raw.wav"),wave,SR,subtype="FLOAT")
                session.waves[key] = wave
                # Retain the baseline and the six latest edited variants.
                if len(session.waves)>7:
                    oldest = next(k for k in session.waves if k != BASE_CONTROL)
                    if oldest != key:
                        del session.waves[oldest]
                        session.pitch_views.pop(oldest, None)
                        session.repair_details.pop(oldest, None)
            session.current = key
            return self._render(session,float(gain_db))

    @torch.inference_mode()
    def pitch_view(self, identifier):
        from demo.live_pitch import overlay
        from demo.vendor.pitch_utils import pitch
        with self.lock:
            session = self.sessions[identifier]
            key = session.current
            if key not in session.pitch_views:
                wave = torch.from_numpy(session.waves[key]).to(self.device)
                output = pitch(wave, self.models())
                session.pitch_views[key] = overlay(session.source["f0"].numpy(), output,
                    session.base_shift+key[0], session.backing is not None)
            return session.pitch_views[key]

    def volume(self, identifier, source, reference, gain_db):
        with self.lock:
            return self._render(self._get(identifier,source,reference),float(gain_db))

    def pitch_report(self, identifier, source, reference, reference_f0=None):
        """Export an immutable, self-contained snapshot without rerunning SVC."""
        from pitch_compare import read_reference, write_report
        with self.lock:
            session = self._get(identifier, source, reference)
            annotation = read_reference(Path(reference_f0)) if reference_f0 else None
            dest = session.directory/("pitch_report_"+uuid.uuid4().hex[:10])
            dest.mkdir()
            current = dest/"current_raw.wav"
            sf.write(current, session.waves[session.current], SR, subtype="FLOAT")
            total = session.base_shift+session.current[0]
            outputs = [(f"转换基线（{session.base_shift:+g} 半音）",session.directory/"baseline_raw.wav"),
                       (f"当前效果（{total:+g} 半音）",current)]
            write_report(dest, session.directory/"source.wav", outputs, {}, annotation, [], self.models()[2],
                "网页当前设置快照；按音频起点对齐；无人工标注时以原唱 RMVPE 为参照",
                semi_tone_shift=int(total))
            snapshot = {**session.metadata, "control_snapshot":list(session.current),
                        "repair_details":session.repair_details.get(session.current, {}),
                        "reference_f0_sha256":digest(reference_f0) if reference_f0 else None,
                        "reference_kind":"human F0" if reference_f0 else "estimated source RMVPE",
                        "note":"Snapshot of raw synthesis before playback gain. No new conversion."}
            (dest/"settings.json").write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
            archive = dest.with_suffix(".zip")
            with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
                for file in dest.iterdir():
                    if file.is_file():
                        z.write(file,file.name)
            return str(archive),str(dest/"frames.csv"),"报告已生成。ZIP 解压后打开 report.html；这是点击时的设置快照，改动设置后请重新生成。"
