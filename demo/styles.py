"""Portable GTSinger style directions and user-facing descriptions."""
from functools import lru_cache
import math
from pathlib import Path

import torch

STYLE_BANK=Path(__file__).resolve().parent/"assets/style_bank.pt"
DEFAULT_STYLE="tech_breathy"
FAMILIES={"technique":"唱法","emotion":"情绪","pace":"速度特征",
          "range":"音区特征","singing_method":"唱法类别"}


def inject_style(style,direction,alpha):
    alpha=float(alpha)
    if not math.isfinite(alpha) or not 0<=alpha<=6:
        raise ValueError("风格强度 α 需在 0 至 6 之间。")
    if alpha==0:return style.clone()
    edited=style+alpha*direction.to(style)
    return edited*(style.norm(dim=-1,keepdim=True)/edited.norm(dim=-1,keepdim=True).clamp_min(1e-8))


@lru_cache(maxsize=2)
def read_style_bank(path=STYLE_BANK):
    payload=torch.load(path,map_location="cpu",weights_only=True)
    directions=payload["directions"]
    if payload.get("schema")!=1 or set(directions)!=set(payload["styles"]) or len(directions)!=16:
        raise ValueError("风格方向文件格式不正确。")
    for value in directions.values():
        if value.shape!=(192,) or not torch.isfinite(value).all() or value.norm()<1e-8:
            raise ValueError("风格方向包含无效数值。")
    return directions,payload


def style_choices():
    _,payload=read_style_bank()
    return [(FAMILIES[meta["family"]]+" · "+meta["label"],identifier)
            for identifier,meta in payload["styles"].items()]


def style_note(identifier):
    _,payload=read_style_bank()
    if identifier not in payload["styles"]:raise ValueError("请选择提供的风格。")
    meta=payload["styles"][identifier]
    if meta["family"]=="pace":
        return "速度标签用于音色特征对照，音频时长保持不变。"
    if meta["family"]=="range":
        return "音区标签用于音色特征对照；整体升降调请使用“额外音高”。"
    if meta["family"]=="singing_method":
        return "流行／美声方向来自不同歌手群体，比较效果时请同时留意声线变化。"
    if identifier in ("tech_vibrato","tech_glissando"):
        return "比较颤音或滑音的听感；旋律音高仍由源歌声和移调设置决定。"
    if meta["family"]=="emotion":
        return "使用同歌手、不同歌曲提取的情绪方向。可先在试听室比较效果，再逐步增加 α。"
    return "α=0 关闭风格；逐步增加强度，比较唱法与声线变化。"
