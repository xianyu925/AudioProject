"""Bridge the shared pitch/ornament repair pipeline into the style/energy studio."""
from pathlib import Path
from types import SimpleNamespace
import uuid

import numpy as np
import soundfile as sf
import torch

from demo.audio_tools import SR
from demo.styles import inject_style
from demo.vendor.adapter import mel_energy_db
from demo.vendor.pitch_utils import CHECKPOINT, CONFIG, seed_all
from demo.runtime import inference_dtype, precision_label


def synthesize_repaired(engine, session, semitones, enabled, energy_db, pattern,
                        style_alpha, style_id, breath_labels=None):
    from my_inference import run_inference

    def style_transform(style):
        return inject_style(style, engine.style_direction(style_id), style_alpha) if style_alpha else style

    def energy_transform(condition, mel):
        if not enabled or not energy_db:
            return condition
        energy = mel_energy_db(mel)
        t = torch.linspace(0, 1, energy.shape[-1], device=engine.device)
        envelope = {"均匀": torch.ones_like(t), "渐强": t*t*(3-2*t),
                    "渐弱": 1-t*t*(3-2*t)}[pattern]
        return condition + engine.energy_model()(energy, (energy_db*envelope)[None])

    args = SimpleNamespace(
        source=str(session.directory/"source.wav"), target=str(session.directory/"reference.wav"),
        checkpoint=str(CHECKPOINT), config=str(CONFIG), fp16=engine.device.type == "cuda", f0_condition=True,
        semi_tone_shift=float(session.base_shift+semitones), diffusion_steps=session.steps,
        length_adjust=1.0, inference_cfg_rate=0.7, output=str(session.directory),
        expname="pitch_repair", uuid=uuid.uuid4().hex, repair_high=True,
        inference_dtype=inference_dtype(engine.device),
    )
    register_spans = []
    repair_details = {}
    if breath_labels:
        from modules.breath_repair import read_breath_labels
        args.protected_breath_spans = read_breath_labels(breath_labels)
    seed_all(session.seed)
    path = run_inference(args, engine.models(), device=engine.device,
        target_style_transform=style_transform, source_condition_transform=energy_transform,
        register_repair_observer=lambda spans: register_spans.extend(spans),
        repair_observer=repair_details.update)
    wave, rate = sf.read(path, dtype="float32")
    if rate != SR or wave.ndim != 1 or not np.isfinite(wave).all() or not np.any(wave):
        raise ValueError("音高修复返回了无效音频。")
    return wave, {"pitch_pipeline": "shared run_inference --repair-high",
                  "register_repair_frame_spans": [[int(a), int(b)] for a, b in register_spans],
                  **repair_details,
                  "precision": precision_label(engine.device),
                  "raw_output": str(Path(path).relative_to(session.directory))}


def restore_breaths(session, wave, labels):
    from modules.breath_repair import read_breath_labels, recover_breath_gain
    spans = read_breath_labels(labels)
    source, rate = sf.read(session.directory/"source.wav", dtype="float32")
    if any(end > len(source)/rate for _, end in spans):
        raise ValueError("呼吸标注超出源音频时长；标注必须与本次输入音频对应。")
    restored, kept = recover_breath_gain(source, wave, rate, spans)
    return restored, {"breath_method": "verified AP intervals; gain recovery only",
                      "breath_requested_spans_s": spans, "breath_applied_spans_s_db": kept}
