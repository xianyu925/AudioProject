"""Local device/precision policy shared by the studio and repair pipeline."""
from contextlib import nullcontext
import logging

import torch

LOG = logging.getLogger(__name__)


def resolve_device(requested="auto"):
    """Prefer local CUDA, fall back only when CUDA is unavailable."""
    value = str(requested or "auto")
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("支持 auto、cpu、cuda:0 等 CUDA 设备。")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            LOG.warning("CUDA 不可用，改用本机 CPU。")
            return torch.device("cpu")
        index = device.index if device.index is not None else 0
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA 设备 {index} 不存在，请检查 --device。")
        return torch.device("cuda", index)
    return device


def inference_dtype(device):
    device = torch.device(device)
    if device.type == "cpu":
        return torch.float32
    # Ampere and later have native BF16; older CUDA cards use FP16.
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def inference_context(device, dtype=None):
    device = torch.device(device)
    dtype = dtype or inference_dtype(device)
    if device.type == "cpu" or dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def precision_label(device):
    name = {torch.float32:"FP32", torch.float16:"FP16", torch.bfloat16:"BF16"}[inference_dtype(device)]
    return f"{name} CFM / float32 features"
