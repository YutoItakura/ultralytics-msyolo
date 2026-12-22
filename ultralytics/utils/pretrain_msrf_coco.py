"""Pretrain ONLY the DWConv branch (dw3, dw5, GroupNorm, optional scale_align) of
MSAttnS1Fusion layers in yolov8m-msattn1, yolov8m-msattn1-p3, and yolov8m-msattn1-p34
on standard COCO (3ch RGB), then cleanly transplant the learned DWConv weights back into
the original 4-channel multispectral checkpoints.

Designed for fast execution on Google Colab A100 using COCO val2017 (5,000 images:
4,500 train / 500 val, ~820 MB total download).

Usage (Google Colab / CLI):
    python -m ultralytics.utils.pretrain_msrf_coco --epochs 10 --batch 32 --imgsz 640 \
        --out-dir /content/drive/MyDrive/msrf_coco_weights
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import urllib.request
import zipfile

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules import MSAttnS1Fusion, MSRFCAFusion

FUSION_TYPES = (MSAttnS1Fusion, MSRFCAFusion)

TARGET_MODELS = {
    "yolov8m-msattn1": [23, 24, 25],
    "yolov8m-msattn1-p3": [23],
    "yolov8m-msattn1-p34": [23, 24],
    "yolov8m-msrf-ca": [23, 24, 25],
    "yolov8m-msrf-ca-p3": [23],
    "yolov8m-msrf-ca-p34": [23, 24],
    "yolov8m-msrf-prog": [13, 20, 29],
    "yolov8m-msrf-prog-p3": [13],
    "yolov8m-msrf-prog-p34": [13, 20],
}

COCO_LABELS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
COCO_VAL_IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"


def _download_and_extract(url: str, zip_path: Path, extract_to: Path):
    if not zip_path.exists():
        print(f"[Download] {url} -> {zip_path}", flush=True)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, str(zip_path))
    print(f"[Extract] {zip_path} -> {extract_to}", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)


def prepare_coco_val5k(work_dir: Path, n_val: int = 500) -> Path:
    """Download COCO val2017 (5,000 images, ~820 MB total) and create a 4,500/500 train/val YAML."""
    coco_root = work_dir / "coco_val5k"
    yaml_path = coco_root / "coco_val5k.yaml"
    if yaml_path.exists() and (coco_root / "train.txt").exists() and (coco_root / "val.txt").exists():
        print(f"[Dataset] Reusing prepared dataset: {yaml_path}", flush=True)
        return yaml_path

    coco_root.mkdir(parents=True, exist_ok=True)
    if not (coco_root / "coco" / "labels" / "val2017").exists():
        _download_and_extract(COCO_LABELS_URL, coco_root / "coco2017labels.zip", coco_root)

    img_dir = coco_root / "coco" / "images" / "val2017"
    if not img_dir.exists() or len(list(img_dir.glob("*.jpg"))) < 1000:
        img_dir.parent.mkdir(parents=True, exist_ok=True)
        _download_and_extract(COCO_VAL_IMAGES_URL, coco_root / "val2017.zip", img_dir.parent)

    imgs = sorted(img_dir.glob("*.jpg"))
    if len(imgs) < 1000:
        raise RuntimeError(f"Expected ~5000 COCO val2017 images in {img_dir}, found {len(imgs)}")

    train_imgs = imgs[:-n_val]
    val_imgs = imgs[-n_val:]
    (coco_root / "train.txt").write_text("\n".join(str(p.resolve()) for p in train_imgs) + "\n", encoding="utf-8")
    (coco_root / "val.txt").write_text("\n".join(str(p.resolve()) for p in val_imgs) + "\n", encoding="utf-8")

    from ultralytics.utils import ROOT, YAML

    coco_cfg = YAML.load(ROOT / "cfg" / "datasets" / "coco.yaml")
    names = coco_cfg["names"]
    yaml_lines = [
        f"path: {coco_root.resolve().as_posix()}",
        "train: train.txt",
        "val: val.txt",
        "names:",
    ] + [f"  {k}: {v}" for k, v in names.items()]
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"[Dataset] Prepared COCO val5k: {len(train_imgs)} train / {len(val_imgs)} val -> {yaml_path}", flush=True)
    return yaml_path


def freeze_non_dwconv_params(trainer, fusion_indices: list[int], train_scale_align: bool = False):
    """Ensure ONLY DWConv + GroupNorm (+ Coordinate Attention for MSRFCAFusion, and optionally scale_align)
    inside target fusion layers are trainable. Freeze 1x1 conv and put all frozen BatchNorm2d layers in eval mode.
    """
    model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    trainable_names = []
    for idx, layer in enumerate(model.model):
        is_target_fusion = idx in fusion_indices and isinstance(layer, FUSION_TYPES)
        if not is_target_fusion:
            for p in layer.parameters():
                p.requires_grad = False
            for m in layer.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        else:
            for pname, p in layer.named_parameters():
                if pname.startswith("conv."):
                    p.requires_grad = False
                elif pname == "scale_align" and not train_scale_align:
                    p.requires_grad = False
                else:
                    p.requires_grad = True
                    trainable_names.append(f"model.{idx}.{pname}")
    return trainable_names


def transplant_dwconv_to_4ch(
    orig_4ch_pt: Path,
    trained_3ch_pt: Path,
    out_4ch_pt: Path,
    fusion_indices: list[int],
    reset_scale_align: bool = True,
):
    """Copy ONLY the COCO-trained DWConv/GroupNorm (and Coordinate Attention for MSRFCAFusion, plus optionally
    scale_align) weights from trained_3ch_pt into a clean copy of the original 4ch checkpoint, preserving 100% of
    backbone/neck/head weights, BatchNorm stats, 4ch stem weights, and 1x1 conv [0.5*I|0.5*I].
    """
    orig_ckpt = torch.load(orig_4ch_pt, map_location="cpu", weights_only=False)
    trained_ckpt = torch.load(trained_3ch_pt, map_location="cpu", weights_only=False)

    dst_model = deepcopy(orig_ckpt["model"]).float()
    src_model = (trained_ckpt.get("ema") or trained_ckpt["model"]).float()

    copied_keys = []
    max_delta = 0.0
    for idx in fusion_indices:
        dst_layer = dst_model.model[idx]
        src_layer = src_model.model[idx]
        assert isinstance(dst_layer, FUSION_TYPES) and type(dst_layer) is type(src_layer), (
            f"Layer {idx} mismatch: {type(dst_layer)} vs {type(src_layer)}"
        )
        dst_sd = dst_layer.state_dict()
        src_sd = src_layer.state_dict()
        keys_to_copy = [
            "dw3_a.weight",
            "dw5_a.weight",
            "dw3_b.weight",
            "dw5_b.weight",
            "norm_a.weight",
            "norm_a.bias",
            "norm_b.weight",
            "norm_b.bias",
        ]
        if isinstance(dst_layer, MSRFCAFusion):
            keys_to_copy.extend(k for k in dst_sd if k.startswith("ca."))
        for k in keys_to_copy:
            if dst_sd[k].is_floating_point():
                delta = (src_sd[k] - dst_sd[k]).abs().max().item()
                max_delta = max(max_delta, delta)
            dst_sd[k].copy_(src_sd[k])
            copied_keys.append(f"model.{idx}.{k}")
        if not reset_scale_align:
            dst_sd["scale_align"].copy_(src_sd["scale_align"])
            copied_keys.append(f"model.{idx}.scale_align")
        else:
            dst_sd["scale_align"].fill_(0.05)

    out_ckpt = deepcopy(orig_ckpt)
    out_ckpt["model"] = dst_model.half()
    out_ckpt["ema"] = None
    out_ckpt["optimizer"] = None
    out_ckpt["epoch"] = -1
    out_4ch_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, out_4ch_pt)
    print(
        f"[Transplant OK] {out_4ch_pt}: copied {len(copied_keys)} fusion tensors "
        f"(max weight delta from init = {max_delta:.4f}, 1x1 conv & 4ch backbone untouched)",
        flush=True,
    )


def transplant_msattn1_to_prog(
    src_msattn1_pt: Path | str,
    base_prog_pt: Path | str,
    out_prog_pt: Path | str,
    index_pairs: list[tuple[int, int]],
    reset_scale_align: bool = True,
) -> Path:
    """Copy COCO-pretrained DWConv + GroupNorm weights from an ``msattn1*`` checkpoint into a
    ``msrf-prog*`` checkpoint while keeping ``MSInject.gamma = 0``, ``1x1 conv = [0.5*I|0.5*I]``,
    and all 4ch backbone/neck/head weights untouched.

    Args:
        src_msattn1_pt: Source ``yolov8m-msattn1*-coco.pt`` checkpoint.
        base_prog_pt: Base ``yolov8m-msrf-prog*.pt`` checkpoint (downloaded/resolved if needed).
        out_prog_pt: Destination path for the transplanted checkpoint.
        index_pairs: List of ``(src_layer_idx, dst_layer_idx)`` pairs, e.g. ``[(23, 13), (24, 20), (25, 29)]``.
        reset_scale_align: Keep ``scale_align`` at ``0.05`` (True) or copy from source (False).
    """
    from ultralytics.nn.modules import MSInject

    src_ckpt = torch.load(src_msattn1_pt, map_location="cpu", weights_only=False)
    dst_ckpt = torch.load(base_prog_pt, map_location="cpu", weights_only=False)

    src_model = (src_ckpt.get("ema") or src_ckpt["model"]).float()
    dst_model = deepcopy(dst_ckpt["model"]).float()

    copied = 0
    max_delta = 0.0
    for src_idx, dst_idx in index_pairs:
        src_layer = src_model.model[src_idx]
        dst_layer = dst_model.model[dst_idx]
        assert isinstance(src_layer, MSAttnS1Fusion) and isinstance(dst_layer, MSAttnS1Fusion), (
            f"Layer mismatch {src_idx}->{dst_idx}: {type(src_layer)} vs {type(dst_layer)}"
        )
        src_sd, dst_sd = src_layer.state_dict(), dst_layer.state_dict()
        for k in (
            "dw3_a.weight",
            "dw5_a.weight",
            "dw3_b.weight",
            "dw5_b.weight",
            "norm_a.weight",
            "norm_a.bias",
            "norm_b.weight",
            "norm_b.bias",
        ):
            delta = (src_sd[k] - dst_sd[k]).abs().max().item()
            max_delta = max(max_delta, delta)
            dst_sd[k].copy_(src_sd[k])
            copied += 1
        if reset_scale_align:
            dst_sd["scale_align"].fill_(0.05)
        else:
            dst_sd["scale_align"].copy_(src_sd["scale_align"])
            copied += 1

    for m in dst_model.model:
        if isinstance(m, MSInject):
            m.reset_identity()

    out_ckpt = deepcopy(dst_ckpt)
    out_ckpt["model"] = dst_model.half()
    out_ckpt["ema"] = None
    out_ckpt["optimizer"] = None
    out_ckpt["epoch"] = -1
    out_path = Path(out_prog_pt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, out_path)
    print(
        f"[Transplant msattn1->prog OK] {out_path}: copied {copied} DWConv/GN tensors "
        f"(max delta = {max_delta:.4f}, MSInject.gamma = 0.0)",
        flush=True,
    )
    return out_path


def pretrain_one_model(
    model_name: str,
    fusion_indices: list[int],
    data_yaml: Path,
    out_dir: Path,
    work_dir: Path,
    epochs: int = 10,
    batch: int = 32,
    imgsz: int = 640,
    lr0: float = 0.002,
    fraction: float = 1.0,
    train_scale_align: bool = False,
    device: str | int = 0,
    workers: int = 4,
    amp: bool = True,
    weights_dir: Path | None = None,
) -> Path:
    src_pt = (
        (weights_dir / f"{model_name}.pt")
        if weights_dir and (weights_dir / f"{model_name}.pt").exists()
        else Path(f"{model_name}.pt")
    )
    model = YOLO(str(src_pt))
    resolved_orig_pt = Path(model.ckpt_path) if getattr(model, "ckpt_path", None) else src_pt

    n_layers = len(model.model.model)
    freeze_layers = [i for i in range(n_layers) if i not in fusion_indices]

    def on_train_start(trainer):
        names = freeze_non_dwconv_params(trainer, fusion_indices, train_scale_align=train_scale_align)
        n_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        print(
            f"[Freeze Verified] {model_name}: {len(names)} tensors ({n_params:,} params) trainable -> {names[:6]}...",
            flush=True,
        )

    def on_train_epoch_start(trainer):
        freeze_non_dwconv_params(trainer, fusion_indices, train_scale_align=train_scale_align)

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_epoch_start", on_train_epoch_start)

    run_project = work_dir.resolve() / "runs_coco_pretrain"
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        nbs=batch,
        fraction=fraction,
        freeze=freeze_layers,
        optimizer="AdamW",
        lr0=lr0,
        lrf=0.1,
        warmup_epochs=0.5 if epochs > 1 else 0.0,
        mosaic=0.0,
        close_mosaic=0,
        device=device,
        workers=workers,
        amp=amp,
        project=str(run_project),
        name=model_name,
        exist_ok=True,
        plots=False,
        val=True,
    )

    save_dir = Path(model.trainer.save_dir) if getattr(model, "trainer", None) is not None else (run_project / model_name)
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    trained_pt = best_pt if best_pt.exists() else last_pt

    out_4ch_pt = out_dir / f"{model_name}-coco.pt"
    transplant_dwconv_to_4ch(
        orig_4ch_pt=resolved_orig_pt,
        trained_3ch_pt=trained_pt,
        out_4ch_pt=out_4ch_pt,
        fusion_indices=fusion_indices,
        reset_scale_align=not train_scale_align,
    )
    return out_4ch_pt


def main():
    parser = argparse.ArgumentParser(description="Pretrain MSAttnS1Fusion DWConv weights on COCO.")
    parser.add_argument(
        "--data",
        type=str,
        default="coco_val5k",
        help="'coco_val5k' (fast ~820MB, 4500/500 split) or path to YAML (e.g. 'coco.yaml')",
    )
    parser.add_argument("--models", nargs="+", default=list(TARGET_MODELS.keys()), choices=list(TARGET_MODELS.keys()))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=0.002)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--train-scale-align", action="store_true")
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=Path("./coco_pretrain_work"))
    parser.add_argument("--out-dir", type=Path, default=Path("./coco_pretrained_weights"))
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument(
        "--transplant-to-prog",
        type=Path,
        default=None,
        help="Directory containing yolov8m-msattn1*-coco.pt; transplants their DWConv weights into yolov8m-msrf-prog*-coco.pt.",
    )
    args = parser.parse_args()

    if args.transplant_to_prog is not None:
        from ultralytics.utils.downloads import attempt_download_asset

        src_dir = args.transplant_to_prog
        out_dir = args.out_dir if args.out_dir != Path("./coco_pretrained_weights") else src_dir
        mapping = [
            ("yolov8m-msattn1-coco.pt", "yolov8m-msrf-prog.pt", "yolov8m-msrf-prog-coco.pt", [(23, 13), (24, 20), (25, 29)]),
            ("yolov8m-msattn1-p3-coco.pt", "yolov8m-msrf-prog-p3.pt", "yolov8m-msrf-prog-p3-coco.pt", [(23, 13)]),
            ("yolov8m-msattn1-p34-coco.pt", "yolov8m-msrf-prog-p34.pt", "yolov8m-msrf-prog-p34-coco.pt", [(23, 13), (24, 20)]),
        ]
        for src_name, base_name, out_name, pairs in mapping:
            src_pt = src_dir / src_name
            if not src_pt.exists():
                print(f"[Skip] Not found: {src_pt}", flush=True)
                continue
            base_pt = (
                (args.weights_dir / base_name)
                if args.weights_dir and (args.weights_dir / base_name).exists()
                else Path(attempt_download_asset(base_name))
            )
            transplant_msattn1_to_prog(
                src_msattn1_pt=src_pt,
                base_prog_pt=base_pt,
                out_prog_pt=out_dir / out_name,
                index_pairs=pairs,
                reset_scale_align=not args.train_scale_align,
            )
        return

    data_yaml = prepare_coco_val5k(args.work_dir) if args.data == "coco_val5k" else Path(args.data)

    device: str | int = int(args.device) if args.device.isdigit() else args.device
    outputs = []
    for name in args.models:
        print(f"\n==================== Pretraining DWConv: {name} ====================", flush=True)
        out_pt = pretrain_one_model(
            model_name=name,
            fusion_indices=TARGET_MODELS[name],
            data_yaml=data_yaml,
            out_dir=args.out_dir,
            work_dir=args.work_dir,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            lr0=args.lr0,
            fraction=args.fraction,
            train_scale_align=args.train_scale_align,
            device=device,
            workers=workers if (workers := args.workers) is not None else 4,
            amp=not args.no_amp,
            weights_dir=args.weights_dir,
        )
        outputs.append(out_pt)

    print("\n=== All COCO-Pretrained 4ch Checkpoints Ready ===", flush=True)
    for p in outputs:
        print(f"  {p.resolve()}", flush=True)


if __name__ == "__main__":
    main()
