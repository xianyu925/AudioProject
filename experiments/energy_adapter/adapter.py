"""Energy edits injected into the frozen length-regulated content condition.

This module controls acoustic energy, not singing technique or vocal effort.
An all-zero edit produces an exactly zero residual, including after training.
"""
import math

import torch
from torch import nn


def mel_energy_db(mel):
    """RMS of linear mel magnitudes, in dB (not dBFS or LUFS)."""
    return (torch.logsumexp(2 * mel.float(), dim=-2) - math.log(mel.shape[-2])) * (10 / math.log(10))


class EnergyAdapter(nn.Module):
    def __init__(self, channels=768, hidden=128, energy_mean=-25.0, energy_std=15.0):
        super().__init__()
        self.register_buffer("energy_mean", torch.tensor(float(energy_mean)))
        self.register_buffer("energy_std", torch.tensor(float(energy_std)).clamp_min(1.0))
        self.input = nn.Conv1d(3, hidden, 5, padding=2)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d))
            for d in (1, 2, 4)
        ])
        self.output = nn.Conv1d(hidden, channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, source_energy, edit_db, valid=None):
        if source_energy.shape != edit_db.shape or source_energy.ndim != 2:
            raise ValueError("Expected source_energy and edit_db in [batch, frames]")
        features = torch.stack([
            (source_energy - self.energy_mean) / self.energy_std,
            (source_energy + edit_db - self.energy_mean) / self.energy_std,
            edit_db / 6.0,
        ], dim=1)
        if valid is not None:
            features = features * valid[:, None]
        h = self.input(features)
        for block in self.blocks:
            h = h + block(h)
        residual = self.output(torch.nn.functional.silu(h)).transpose(1, 2)
        residual = residual * (edit_db / 6.0).clamp(-1, 1).unsqueeze(-1)
        if valid is not None:
            residual = residual * valid.unsqueeze(-1)
        return residual


def edit_curve(name, energy, amplitude=6.0):
    """All curves are in dB; time axis is the last dimension."""
    t = torch.linspace(0, 1, energy.shape[-1], device=energy.device)
    if name == "neutral":
        return torch.zeros_like(energy)
    if name == "quieter":
        return torch.full_like(energy, -amplitude)
    if name == "louder":
        return torch.full_like(energy, amplitude)
    if name == "crescendo":
        return ((t * t * (3 - 2 * t)) * 2 - 1).expand_as(energy) * amplitude
    if name == "contrast":
        active = energy > energy.max(dim=-1, keepdim=True).values - 40
        mean = (energy * active).sum(-1, keepdim=True) / active.sum(-1, keepdim=True).clamp_min(1)
        return (0.5 * (energy - mean)).clamp(-amplitude, amplitude)
    raise ValueError(name)
