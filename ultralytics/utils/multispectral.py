# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Utilities for the YOLOv8 multispectral middle-fusion model (``yolov8-msmid.yaml``).

Converts official single-stream YOLOv8 checkpoints (``yolov8{n,s,m,l,x}.pt``) into dual-stream ``yolov8{scale}-msmid.pt``
checkpoints:

- Both backbones (stream A: G,R / stream B: NIR,RE) are initialized from the YOLOv8 backbone (layers 0-9).
- The stem conv input channels are re-mapped from RGB so that, per output filter, the sum over input channels is
  preserved (a grey input therefore produces exactly the same stem activation as the original model):
    stream A (G, R):  w_G = W_G + W_B / 2,  w_R = W_R + W_B / 2
    stream B (n ch):  w_k = (W_R + W_G + W_B) / n
- The MSFusion 1x1 convs are initialized as the average of both streams.
- The neck/head (layers 10-22) is copied with an index offset of +16.

Examples:
    >>> from ultralytics.utils.multispectral import convert_yolov8_to_msmid
    >>> convert_yolov8_to_msmid("yolov8m.pt", "yolov8m-msmid.pt", ch=4)
    >>> from ultralytics import YOLO
    >>> model = YOLO("yolov8m-msmid.pt")
"""

from __future__ import annotations

import re
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import torch

from ultralytics.utils import LOGGER

MSMID_REPO = "YutoItakura/ultralytics-msyolo"  # GitHub repo hosting pre-converted weights in weights/
MSMID_BRANCH = "main"
MSMID_NAME_RE = re.compile(
    r"yolov8([nslmx])-(msmid|mscmg|mscg|msattn|msattn1|msattn1-p3|msattn1-p34|msattn12|msattn13|msrf-ca|msrf-ca-p3|msrf-ca-p34|msrf-prog|msrf-prog-p3|msrf-prog-p34)\.pt"
)

N_BACKBONE = 10  # YOLOv8 backbone layers 0-9
OFFSET_A, OFFSET_B, OFFSET_HEAD = 2, 13, 16  # layer index offsets in yolov8-msmid.yaml
RGB = {"R": 0, "G": 1, "B": 2}  # channel order of official YOLOv8 stem weights (trained on RGB)


def _map_key(k: str, progressive: bool = False) -> list[str]:
    """Map a yolov8.yaml state_dict key to its destination key(s) in a dual-stream multispectral YAML."""
    parts = k.split(".")
    if parts[0] != "model" or not parts[1].isdigit():
        return []
    i = int(parts[1])
    rest = ".".join(parts[2:])
    if progressive:
        if i <= 4:
            return [f"model.{i + 2}.{rest}", f"model.{i + 8}.{rest}"]
        if i <= 6:
            return [f"model.{i + 11}.{rest}", f"model.{i + 13}.{rest}"]
        if i < N_BACKBONE:
            return [f"model.{i + 16}.{rest}", f"model.{i + 19}.{rest}"]
        return [f"model.{i + 20}.{rest}"]
    if i < N_BACKBONE:
        return [f"model.{i + OFFSET_A}.{rest}", f"model.{i + OFFSET_B}.{rest}"]
    return [f"model.{i + OFFSET_HEAD}.{rest}"]


def _stem_weights(w: torch.Tensor, n_a: int, n_b: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build stream A and stream B stem conv weights from an RGB stem conv weight.

    Supports:
        - ``n_a == 2`` (3ch/4ch): stream A = ``(G, R)``, stream B = ``(NIR|RE)``
        - ``n_a == 1, n_b == 1`` (2ch Base): stream A = ``(G,)``, stream B = ``(R,)``
    """
    wr, wg, wb = (w[:, RGB[c] : RGB[c] + 1] for c in "RGB")
    if n_a == 2:
        w_a = torch.cat([wg + wb / 2, wr + wb / 2], 1)  # (G, R) order as stored in the TIFF
        w_b = w.sum(1, keepdim=True).repeat(1, n_b, 1, 1) / n_b
        return w_a, w_b
    if n_a == 1 and n_b == 1:
        ref_mag = w.sum(1, keepdim=True).abs().mean()
        w_a = wg + wb / 2
        w_a = w_a * (ref_mag / w_a.sum(1, keepdim=True).abs().mean().clamp(min=1e-12))
        w_b = wr + wb / 2
        w_b = w_b * (ref_mag / w_b.sum(1, keepdim=True).abs().mean().clamp(min=1e-12))
        return w_a, w_b
    raise AssertionError(f"Unsupported stream channel split: n_a={n_a}, n_b={n_b}")


def convert_yolov8_to_msmid(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    variant: str = "msmid",
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 detection checkpoint into a dual-stream middle-fusion checkpoint.

    Args:
        src (str | Path): Source YOLOv8 checkpoint (downloaded automatically if it's an official name).
        dst (str | Path, optional): Output path. Defaults to ``yolov8{scale}-{variant}.pt`` next to the source.
        ch (int): Number of input channels of the multispectral TIFFs (3 or 4).
        cfg (str, optional): Model YAML. Defaults to ``yolov8{scale}-{variant}.yaml``.
        variant (str): Model variant name (``"msmid"`` or ``"mscmg"``).
        verbose (bool): Print transfer summary.

    Returns:
        (Path): Path to the saved checkpoint.
    """
    from ultralytics import __version__
    from ultralytics.nn.modules import (
        CGFusion,
        CMGFusion,
        MSAttnFusion,
        MSAttnS12Fusion,
        MSAttnS13Fusion,
        MSAttnS1Fusion,
        MSFusion,
        MSInject,
        MSRFCAFusion,
        MSSplit,
    )
    from ultralytics.nn.tasks import DetectionModel, load_checkpoint

    src_model, ckpt_args = load_checkpoint(src, fuse=False)
    scale = src_model.yaml.get("scale") or re.search(r"yolov8([nslmx])", Path(str(src)).stem).group(1)
    cfg = cfg or f"yolov8{scale}-{variant}.yaml"
    dst = Path(dst) if dst else Path(str(src)).with_name(f"yolov8{scale}-{variant}.pt")

    model = DetectionModel(cfg, ch=ch, nc=src_model.yaml["nc"], verbose=False)
    model.names = deepcopy(src_model.names)
    csd = src_model.float().state_dict()
    sd = model.state_dict()

    # Stream split channel counts and layout detection (interleaved progressive vs standard)
    splits = [m for m in model.model if isinstance(m, MSSplit)]
    n_a, n_b = splits[0].c2, splits[1].c2
    is_progressive = any(isinstance(m, MSInject) for m in model.model)

    loaded, skipped = set(), []
    for k, v in csd.items():
        for k2 in _map_key(k, progressive=is_progressive):
            if k2 not in sd:
                skipped.append(k2)
                continue
            if k == "model.0.conv.weight":  # stems: remap RGB -> (G, R) / rest
                w_a, w_b = _stem_weights(v, n_a, n_b)
                v2 = w_a if k2.startswith(f"model.{OFFSET_A}.") else w_b
            else:
                v2 = v
            if sd[k2].shape != v2.shape:
                skipped.append(f"{k2} {tuple(v2.shape)} -> {tuple(sd[k2].shape)}")
                continue
            sd[k2].copy_(v2)
            loaded.add(k2)

    fusion_types = (
        MSFusion,
        CMGFusion,
        CGFusion,
        MSAttnFusion,
        MSAttnS1Fusion,
        MSAttnS12Fusion,
        MSAttnS13Fusion,
        MSInject,
        MSRFCAFusion,
    )
    fusion_keys = {
        f"model.{m.i}.{n}" for m in model.model if isinstance(m, fusion_types) for n, _ in m.named_parameters()
    } | {f"model.{m.i}.{n}" for m in model.model if isinstance(m, fusion_types) for n, _ in m.named_buffers()}
    missing = [k for k in sd if k not in loaded and k not in fusion_keys]
    if verbose:
        LOGGER.info(
            f"MS-{variant} conversion {src} -> {dst}: transferred {len(loaded)}/{len(sd)} tensors "
            f"({len(fusion_keys)} fusion tensors initialized), ch={ch} (A={n_a}, B={n_b})"
        )
    if missing or skipped:
        raise RuntimeError(f"Incomplete weight transfer. missing={missing[:10]} skipped={skipped[:10]}")

    model.args = {**ckpt_args, "model": cfg}
    model.pt_path = str(dst)
    model.task = "detect"
    ckpt = {
        "date": datetime.now().isoformat(),
        "version": __version__,
        "license": "AGPL-3.0 License (https://ultralytics.com/license)",
        "docs": "https://docs.ultralytics.com",
        "epoch": -1,
        "best_fitness": None,
        "model": deepcopy(model).half(),
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": model.args,
        "train_metrics": None,
        "train_results": None,
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, dst)
    return dst


def convert_yolov8_to_mscmg(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into a dual-stream CMGFusion checkpoint (``yolov8{scale}-mscmg.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="mscmg", verbose=verbose)


def convert_yolov8_to_mscg(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into a dual-stream CGFusion checkpoint (``yolov8{scale}-mscg.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="mscg", verbose=verbose)


def convert_yolov8_to_msattn(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into a dual-stream MSAttnFusion checkpoint (``yolov8{scale}-msattn.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msattn", verbose=verbose)


def convert_yolov8_to_msattn1(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into an Ablation Stage-1 checkpoint (``yolov8{scale}-msattn1.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msattn1", verbose=verbose)


def convert_yolov8_to_msattn1_p3(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into a P3-only Stage-1 checkpoint (``yolov8{scale}-msattn1-p3.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msattn1-p3", verbose=verbose)


def convert_yolov8_to_msattn1_p34(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into a P3+P4 Stage-1 checkpoint (``yolov8{scale}-msattn1-p34.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msattn1-p34", verbose=verbose)


def convert_yolov8_to_msattn12(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into an Ablation Stage-1+2 checkpoint (``yolov8{scale}-msattn12.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msattn12", verbose=verbose)


def convert_yolov8_to_msattn13(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into an Ablation Stage-1+3 checkpoint (``yolov8{scale}-msattn13.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msattn13", verbose=verbose)


def convert_yolov8_to_msrf_ca(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into an MSRF + Coordinate Attention checkpoint (``yolov8{scale}-msrf-ca.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msrf-ca", verbose=verbose)


def convert_yolov8_to_msrf_ca_p3(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into a P3-only MSRF + CA checkpoint (``yolov8{scale}-msrf-ca-p3.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msrf-ca-p3", verbose=verbose)


def convert_yolov8_to_msrf_ca_p34(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into a P3+P4 MSRF + CA checkpoint (``yolov8{scale}-msrf-ca-p34.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msrf-ca-p34", verbose=verbose)


def convert_yolov8_to_msrf_prog(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into a Progressive MSRF checkpoint (``yolov8{scale}-msrf-prog.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msrf-prog", verbose=verbose)


def convert_yolov8_to_msrf_prog_p3(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into a P3-only Progressive MSRF checkpoint (``yolov8{scale}-msrf-prog-p3.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msrf-prog-p3", verbose=verbose)


def convert_yolov8_to_msrf_prog_p34(
    src: str | Path = "yolov8m.pt",
    dst: str | Path | None = None,
    ch: int = 4,
    cfg: str | None = None,
    verbose: bool = True,
) -> Path:
    """Convert an official YOLOv8 checkpoint into a P3+P4 Progressive MSRF checkpoint (``yolov8{scale}-msrf-prog-p34.pt``)."""
    return convert_yolov8_to_msmid(src=src, dst=dst, ch=ch, cfg=cfg, variant="msrf-prog-p34", verbose=verbose)


def get_msmid_weights(name: str, file: str | Path) -> str:
    """Resolve ``yolov8{scale}-{msmid|mscmg}.pt``: download from GitHub, or build from official YOLOv8 weights.

    Args:
        name (str): File name, e.g. ``yolov8m-msmid.pt`` or ``yolov8m-mscmg.pt``.
        file (str | Path): Requested local path.

    Returns:
        (str): Local path to the checkpoint.
    """
    from ultralytics.utils.downloads import attempt_download_asset, safe_download

    file = Path(file)
    url = f"https://github.com/{MSMID_REPO}/raw/{MSMID_BRANCH}/weights/{name}"
    try:
        safe_download(url=url, file=file, min_bytes=1e5, retry=1)
        if file.exists():
            return str(file)
    except Exception as e:
        LOGGER.info(f"Pre-converted {name} not available ({e}); converting from official YOLOv8 weights instead.")
    m = MSMID_NAME_RE.fullmatch(name)
    scale, variant = m.group(1), m.group(2)
    src = attempt_download_asset(f"yolov8{scale}.pt")
    return str(convert_yolov8_to_msmid(src, file, variant=variant))
