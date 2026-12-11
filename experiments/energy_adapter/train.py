"""Train only EnergyAdapter through the frozen YingMusic-SVC flow estimator."""
import argparse
import json
import math
from pathlib import Path
import random
import time

from common import (ROOT, HERE, DEFAULT_RUN, digest, save_json, save_torch,
                    seed_all, load_backbone)
from adapter import EnergyAdapter
import torch
from torch.nn import functional as F


def random_edit(length, rng, device):
    t = torch.linspace(0, 1, length, device=device)
    kind = rng.choice(("flat", "flat", "ramp", "ramp", "contrast"))
    if kind == "flat":
        gain = rng.uniform(-6, 6)
        return torch.full((length,), gain, device=device)
    if kind == "ramp":
        left, right = rng.uniform(-6, 6), rng.uniform(-6, 6)
        return left + (right - left) * t.square() * (3 - 2 * t)
    return rng.uniform(-4, 4) * torch.sin(t * math.pi * 2 + rng.uniform(0, 2 * math.pi))


def make_batch(feats, batch_size, frames, prompt_frames, rng, device):
    selected = [rng.choice(feats) for _ in range(batch_size)]
    mels, mus, srs, styles, energies, edits, lengths, prompts, spans = [], [], [], [], [], [], [], [], []
    for feat in selected:
        total = feat["mel"].shape[-1]
        p = min(prompt_frames, max(24, total // 4))
        n = min(frames, total-p)
        window_start = rng.randrange(total-p-n+1)
        if rng.random() < 0.5:
            prompt_start, start = window_start, window_start+p
        else:
            start, prompt_start = window_start, window_start+n
        assert start+n <= prompt_start or prompt_start+p <= start
        spans.append({"target_start": start, "target_end": start+n,
                      "prompt_start": prompt_start, "prompt_end": prompt_start+p, "total": total})
        target = feat["mel"][:, start:start+n].float().to(device)
        edit = random_edit(n, rng, device)
        augmented = (target + edit[None] * (math.log(10) / 20)).clamp_min(math.log(1e-5))
        original_prompt = feat["mel"][:, prompt_start:prompt_start+p].float().to(device)
        mels.append(torch.cat([original_prompt, augmented], dim=-1))
        for key, dest in (("mu", mus), ("style_r", srs)):
            value = feat[key].float().to(device)
            dest.append(torch.cat([value[prompt_start:prompt_start+p], value[start:start+n]], dim=0))
        energies.append(torch.cat([feat["energy"][prompt_start:prompt_start+p], feat["energy"][start:start+n]]).to(device))
        edits.append(torch.cat([torch.zeros(p, device=device), edit]))
        styles.append(feat["style"].to(device))
        lengths.append(p + n)
        prompts.append(p)
    max_len = max(lengths)
    pad = lambda x, dim: F.pad(x, (0, max_len-x.shape[-1])) if dim == -1 else F.pad(x, (0, 0, 0, max_len-x.shape[0]))
    return {
        "mel": torch.stack([pad(x, -1) for x in mels]),
        "mu": torch.stack([pad(x, 0) for x in mus]),
        "style_r": torch.stack([pad(x, 0) for x in srs]),
        "energy": torch.stack([pad(x, -1) for x in energies]),
        "edit": torch.stack([pad(x, -1) for x in edits]),
        "style": torch.stack(styles),
        "lengths": torch.tensor(lengths, device=device),
        "prompts": torch.tensor(prompts, device=device),
        "valid": torch.arange(max_len, device=device)[None] < torch.tensor(lengths, device=device)[:, None],
        "spans": spans,
    }


def objective(model, adapter, batch):
    residual = adapter(batch["energy"], batch["edit"], batch["valid"])
    mu = batch["mu"] + residual
    # Freeze model parameters but retain autograd from its loss into adapter.
    # BF16 supports RTX 5090 and avoids FP16 gradient overflow.
    x1 = batch["mel"]
    t = torch.rand((x1.shape[0], 1, 1), device=x1.device)
    z = torch.randn_like(x1)
    y = (1 - (1 - model.cfm.sigma_min) * t) * z + t * x1
    target_velocity = x1 - (1 - model.cfm.sigma_min) * z
    positions = torch.arange(x1.shape[-1], device=x1.device)[None]
    prompt_mask = positions < batch["prompts"][:, None]
    prompt = x1 * prompt_mask[:, None]
    y = y * ~prompt_mask[:, None]
    if model.cfm.zero_prompt_speech_token:
        mu = mu * ~prompt_mask[:, :, None]
    # The repository CFM.forward passes prompt_lens positionally into DiT's
    # boolean mask_content argument. Call the estimator with named residuals
    # and reproduce its conditional flow target/masked L1 objective here.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        velocity = model.cfm.estimator(y, prompt, batch["lengths"], t[:, 0, 0],
                                      batch["style"], mu, style_r=batch["style_r"])
    loss_mask = batch["valid"] & ~prompt_mask
    error = (velocity.float() - target_velocity).abs() * loss_mask[:, None]
    loss = (error.sum((1, 2)) / (loss_mask.sum(1) * x1.shape[1]).clamp_min(1)).mean()
    penalty = residual.square().mean()
    return loss.float() + 1e-4 * penalty, loss.float(), penalty


def validate(model, adapter, val, args, device):
    adapter.eval()
    # Identical noise, edits and crops each time, independent of train RNG.
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(args.seed + 100)
        rng = random.Random(args.seed + 100)
        losses = []
        with torch.no_grad():
            for _ in range(args.val_batches):
                batch = make_batch(val, args.batch_size, args.frames, args.prompt_frames, rng, device)
                loss, _, _ = objective(model, adapter, batch)
                losses.append(loss.item())
    adapter.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--frames", type=int, default=384)
    p.add_argument("--prompt-frames", type=int, default=96)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-batches", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tag", default="main")
    a = p.parse_args()
    planned_out = a.run / "training" / a.tag
    previous_checkpoint = planned_out / "last.pt"
    if previous_checkpoint.exists():
        if not a.resume:
            p.error("Training output exists; use --resume with the original settings or a new --tag")
        previous_spec = json.loads((planned_out / "spec.json").read_text())
        for key in ("seed", "steps", "batch_size", "frames", "prompt_frames", "lr", "val_every", "val_batches"):
            if getattr(a, key) != previous_spec[key]:
                p.error(f"Resume requires the original {key}={previous_spec[key]}")
        previous_state = torch.load(previous_checkpoint, map_location="cpu", weights_only=False)
        if previous_state["manifest_sha256"] != digest(a.run / "manifest.json"):
            p.error("Resume manifest changed")
        if previous_state["step"] >= a.steps:
            print(f"Already complete: {previous_state['step']} steps; existing outputs preserved", flush=True)
            return
    elif a.resume:
        p.error("No last.pt checkpoint to resume")
    seed_all(a.seed)
    torch.set_num_threads(4)
    device = torch.device(a.device)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError("CUDA GPU with BF16 support is required")
    manifest = json.loads((a.run / "manifest.json").read_text())
    stats = json.loads((a.run / "normalization.json").read_text())
    if stats["missing_features"]:
        raise ValueError("Finish preparing all features before training")
    data = {s: [] for s in ("train", "validation")}
    for row in manifest["rows"]:
        if row["split"] in data:
            f = torch.load(a.run / "features" / (row["id"] + ".pt"), weights_only=True, map_location="cpu")
            f.pop("wave")
            data[row["split"]].append(f)
    print(f"Train={len(data['train'])}; validation={len(data['validation'])}; loading frozen backbone", flush=True)
    model = load_backbone(device)
    adapter_args = {"channels": 768, "hidden": 128, "energy_mean": stats["energy_mean"], "energy_std": stats["energy_std"]}
    adapter = EnergyAdapter(**adapter_args).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=a.lr, weight_decay=0.01)
    out = a.run / "training" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and not a.resume:
        raise ValueError("Training output exists; use --resume or a new --tag")
    spec = {**vars(a), "run": str(a.run), "adapter_args": adapter_args,
            "manifest_sha256": digest(a.run / "manifest.json"), "base": manifest["spec"],
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
            "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
            "code_sha256": {p.name: digest(p) for p in HERE.glob("*.py")},
            "augmentation": "smooth framewise log-mel gain [-6,+6] dB; approximation to smooth waveform gain",
            "loss": "frozen CFM L1 velocity + 1e-4 residual L2; no backbone update", "precision": "bf16 autocast"}
    save_json(out / "spec.json", spec)
    for source in HERE.glob("*.py"):
        snapshot = out / "code" / source.name
        snapshot.parent.mkdir(exist_ok=True)
        if not snapshot.exists():
            snapshot.write_bytes(source.read_bytes())
    rng = random.Random(a.seed)
    best, start_step = float("inf"), 0
    if a.resume:
        ckpt = torch.load(out / "last.pt", weights_only=False, map_location=device)
        if ckpt["manifest_sha256"] != spec["manifest_sha256"]:
            raise ValueError("Resume manifest changed")
        adapter.load_state_dict(ckpt["adapter"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step, best = ckpt["step"], ckpt["best_validation"]
        rng.setstate(ckpt["python_rng"])
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        torch.cuda.set_rng_state(ckpt["cuda_rng"].cpu(), device)
    if start_step == 0:
        baseline = validate(model, adapter, data["validation"], a, device)
        save_json(out / "baseline_validation.json", {"loss": baseline, "batches": a.val_batches})
        print(f"Initial augmented validation loss: {baseline:.6f}", flush=True)
    started = time.monotonic()
    history = (out / "history.jsonl").open("a", buffering=1)
    for step in range(start_step + 1, a.steps + 1):
        adapter.train()
        optimizer.zero_grad(set_to_none=True)
        lr_factor = min(1.0, step / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        optimizer.param_groups[0]["lr"] = a.lr * lr_factor
        batch = make_batch(data["train"], a.batch_size, a.frames, a.prompt_frames, rng, device)
        total, flow, penalty = objective(model, adapter, batch)
        if not torch.isfinite(total):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        record = {"step": step, "loss": flow.item(), "residual_rms": penalty.sqrt().item(),
                  "grad_norm": grad.item(), "lr": optimizer.param_groups[0]["lr"],
                  "elapsed_s": time.monotonic() - started}
        if step % a.val_every == 0 or step == a.steps:
            record["validation_loss"] = validate(model, adapter, data["validation"], a, device)
            improved = record["validation_loss"] < best
            best = min(best, record["validation_loss"])
            state = {
                "adapter": adapter.state_dict(), "adapter_args": adapter_args,
                "optimizer": optimizer.state_dict(), "step": step, "best_validation": best,
                "validation_loss": record["validation_loss"], "manifest_sha256": spec["manifest_sha256"],
                "base_checkpoint_sha256": manifest["spec"]["checkpoint_sha256"],
                "python_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device),
            }
            save_torch(out / "last.pt", state)
            if improved:
                save_torch(out / "best.pt", state)
        if step % 10 == 0 or step == 1 or "validation_loss" in record:
            history.write(json.dumps(record, allow_nan=False) + "\n")
            print(json.dumps(record, allow_nan=False), flush=True)
        if step == 1:
            if any(p.grad is not None for module in model.values() for p in module.parameters()):
                raise AssertionError("Backbone received parameter gradients")
            if not any(p.grad is not None and p.grad.abs().max() > 0 for p in adapter.parameters()):
                raise AssertionError("Adapter received no learning signal")
    history.close()
    save_json(out / "summary.json", {"steps": a.steps, "best_validation_loss": best,
              "training_seconds_this_session": time.monotonic() - started,
              "max_gpu_allocated_gb": torch.cuda.max_memory_allocated(device) / 1024 ** 3})
    print(f"Training complete: {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
