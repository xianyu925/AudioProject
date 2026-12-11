"""Meaningful invariants and an optional real-backbone backward/optimizer check."""
import argparse
import json
import math
import random
import time

from common import DEFAULT_RUN, load_backbone, seed_all
from adapter import EnergyAdapter, edit_curve, mel_energy_db
from train import make_batch, objective
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--device", default="cuda:2")
    a = p.parse_args()
    seed_all(2026)
    torch.set_num_threads(4)
    energy = torch.randn(2, 61)
    edit = torch.randn_like(energy)
    adapter = EnergyAdapter(channels=8, hidden=16)
    assert torch.equal(adapter(energy, edit), torch.zeros(2, 61, 8))
    torch.nn.init.normal_(adapter.output.weight)
    assert torch.equal(adapter(energy, torch.zeros_like(edit)), torch.zeros(2, 61, 8))
    valid = torch.ones_like(energy, dtype=torch.bool)
    valid[:, -10:] = False
    assert not adapter(energy, edit, valid)[:, -10:].any()
    mel = torch.randn(2, 128, 61)
    expected = 0.3 * 20 / math.log(10)
    assert torch.allclose(mel_energy_db(mel+0.3) - mel_energy_db(mel), torch.full_like(energy, expected), atol=2e-5)
    for name in ("neutral", "quieter", "louder", "crescendo", "contrast"):
        curve = edit_curve(name, energy)
        assert curve.shape == energy.shape and curve.abs().max() <= 6
    m = json.loads((DEFAULT_RUN / "manifest.json").read_text())
    songs = {s: {r["song"] for r in m["rows"] if r["split"] == s} for s in ("train", "validation", "test")}
    assert not songs["train"] & songs["test"]
    assert not songs["train"] & songs["validation"]
    assert not songs["validation"] & songs["test"]
    print("PASS: adapter identity, padding mask, dB units, edit bounds, song-disjoint splits", flush=True)
    # Covers short recordings that cannot fit the maximum target + prompt.
    fake = [{"mel": torch.zeros(128, t), "mu": torch.zeros(t, 768),
             "style_r": torch.zeros(t, 192), "energy": torch.zeros(t), "style": torch.zeros(192)}
            for t in (260, 344, 420, 480, 500, 575, 860)]
    rng = random.Random(2026)
    for _ in range(30):
        batch = make_batch(fake, 4, 384, 96, rng, torch.device("cpu"))
        for span in batch["spans"]:
            assert span["target_end"] <= span["prompt_start"] or span["prompt_end"] <= span["target_start"]
            assert max(span["target_end"], span["prompt_end"]) <= span["total"]
    print("PASS: disjoint prompt/target sampling, including short clips", flush=True)
    if not a.gpu:
        return
    device = torch.device(a.device)
    cached = sorted((DEFAULT_RUN / "features").glob("*.pt"))[:8]
    if len(cached) < 4:
        raise ValueError("Prepare at least 4 feature files first")
    feats = [torch.load(p, weights_only=True) for p in cached]
    model = load_backbone(device)
    adapter = EnergyAdapter().to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=2e-4)
    batch = make_batch(feats, 4, 384, 96, random.Random(2026), device)
    started = time.monotonic()
    losses = []
    for step in range(10):
        torch.manual_seed(2026)
        opt.zero_grad(set_to_none=True)
        loss, _, _ = objective(model, adapter, batch)
        loss.backward()
        assert all(p.grad is None for mod in model.values() for p in mod.parameters())
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in adapter.parameters())
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], losses
    assert not adapter(batch["energy"], torch.zeros_like(batch["edit"]), batch["valid"]).any()
    result = {"same_batch_loss_start": losses[0], "same_batch_loss_end": losses[-1],
              "seconds_per_step": (time.monotonic()-started)/10,
              "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated(device)/1024**3}
    print("PASS: real-backbone backward, optimizer loss reduction, frozen weights; " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
