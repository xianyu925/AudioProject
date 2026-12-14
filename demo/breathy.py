"""Norm-preserving injection of the bundled paired breathy direction."""
import math
from pathlib import Path

import torch

BREATHY = Path(__file__).resolve().parent/"assets/breathy_direction.pt"


def inject_breathy(style, direction, alpha):
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0 <= alpha <= 6:
        raise ValueError("气声强度 α 需在 0 至 6 之间。")
    if alpha == 0:
        return style.clone()
    edited = style+alpha*direction.to(style)
    return edited*(style.norm(dim=-1,keepdim=True)/edited.norm(dim=-1,keepdim=True).clamp_min(1e-8))


def read_direction(path=BREATHY):
    payload = torch.load(path,map_location="cpu",weights_only=True)
    direction = payload["direction"]
    if (payload.get("schema") != 1 or direction.shape != (192,)
            or not torch.isfinite(direction).all() or direction.norm() < 1e-8):
        raise ValueError("气声方向文件格式不正确。")
    return direction.float(),payload
