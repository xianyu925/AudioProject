"""Norm-preserving injection of the bundled paired breathy direction."""
from pathlib import Path

import torch
from demo.styles import inject_style

BREATHY = Path(__file__).resolve().parent/"assets/breathy_direction.pt"


def inject_breathy(style, direction, alpha):
    return inject_style(style,direction,alpha)


def read_direction(path=BREATHY):
    payload = torch.load(path,map_location="cpu",weights_only=True)
    direction = payload["direction"]
    if (payload.get("schema") != 1 or direction.shape != (192,)
            or not torch.isfinite(direction).all() or direction.norm() < 1e-8):
        raise ValueError("气声方向文件格式不正确。")
    return direction.float(),payload
