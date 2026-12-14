#!/usr/bin/env python3
"""Create expert-prior filtered pseudo-label datasets for MuralDH.

The script operates on already selected uncertainty-ensemble pseudo labels.
It keeps real labeled samples untouched and only changes ids whose name starts
with ``pseudo_``.
"""

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from tqdm import tqdm


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def robust_norm(x):
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, [1.0, 99.0])
    if hi <= lo + 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def expert_prior(image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)

    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=5.0, sigmaY=5.0)
    high = robust_norm(np.abs(gray - blur))

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = robust_norm(np.sqrt(gx * gx + gy * gy))

    mean = cv2.blur(gray, (21, 21))
    mean_sq = cv2.blur(gray * gray, (21, 21))
    var = robust_norm(np.maximum(mean_sq - mean * mean, 0.0))

    rgb_blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=3.0, sigmaY=3.0)
    chroma_jump = robust_norm(np.mean(np.abs(rgb - rgb_blur), axis=2))

    prior = 0.30 * edge + 0.30 * high + 0.25 * var + 0.15 * chroma_jump
    return robust_norm(prior)


def read_ids(root, split):
    path = root / "MuralDH" / "splits" / f"{split}.txt"
    return [x.strip() for x in path.read_text().splitlines() if x.strip()]


def image_path(root, sid):
    base = root / "MuralDH" / "images"
    for ext in IMG_EXTS:
        p = base / f"{sid}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing image: {sid}")


def mask_path(root, sid):
    p = root / "MuralDH" / "masks" / f"{sid}.png"
    if p.exists():
        return p
    raise FileNotFoundError(f"Missing mask: {sid}")


def load_mask(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8) > 127


def component_stats(mask, prior):
    labels, num = ndimage.label(mask.astype(np.uint8), structure=np.ones((3, 3), dtype=np.uint8))
    rows = []
    for comp_id in range(1, num + 1):
        comp = labels == comp_id
        area = int(comp.sum())
        if area == 0:
            continue
        dil = ndimage.binary_dilation(comp, structure=np.ones((5, 5), dtype=bool), iterations=1)
        ero = ndimage.binary_erosion(comp, structure=np.ones((3, 3), dtype=bool), iterations=1)
        boundary = np.logical_and(dil, ~ero)
        rows.append(
            {
                "id": comp_id,
                "area": area,
                "support": float(prior[comp].mean()),
                "boundary_support": float(prior[boundary].mean()) if boundary.any() else float(prior[comp].mean()),
            }
        )
    return labels, rows


def calibrate(root, labeled_split, support_percentile, min_component_area):
    supports = []
    boundary_supports = []
    areas = []
    image_scores = []
    for sid in read_ids(root, labeled_split):
        img = Image.open(image_path(root, sid)).convert("RGB")
        mask = load_mask(mask_path(root, sid))
        prior = expert_prior(img)
        _, comps = component_stats(mask, prior)
        for comp in comps:
            if comp["area"] >= min_component_area:
                supports.append(comp["support"])
                boundary_supports.append(comp["boundary_support"])
                areas.append(comp["area"])
        image_scores.append(mask_prior_score(mask, prior, comps))

    if not supports:
        supports = [0.0]
        boundary_supports = [0.0]
        areas = [min_component_area]
    return {
        "component_support_floor": float(np.percentile(supports, support_percentile)),
        "component_boundary_floor": float(np.percentile(boundary_supports, support_percentile)),
        "small_area_floor": int(max(1, np.percentile(areas, 5.0))),
        "labeled_image_score_mean": float(np.mean(image_scores)) if image_scores else 0.0,
        "labeled_image_score_std": float(np.std(image_scores)) if image_scores else 0.0,
        "n_component_stats": int(len(supports)),
    }


def mask_prior_score(mask, prior, comps):
    if mask.any():
        fg_support = float(prior[mask].mean())
        fg_top = float(np.percentile(prior[mask], 85.0))
    else:
        fg_support = 0.0
        fg_top = 0.0
    if (~mask).any():
        bg_support = float(prior[~mask].mean())
    else:
        bg_support = 0.0
    comp_penalty = min(len(comps) / 120.0, 1.0)
    area = float(mask.mean())
    area_penalty = max(0.0, area - 0.35) * 2.0
    return fg_support + 0.35 * fg_top + 0.40 * (fg_support - bg_support) - 0.08 * comp_penalty - area_penalty


def prune_mask(mask, prior, calibration, args):
    labels, comps = component_stats(mask, prior)
    if not comps:
        return mask.copy(), {
            "components_before": 0,
            "components_after": 0,
            "removed_components": 0,
            "removed_pixels": 0,
            "removed_ratio": 0.0,
        }

    support_floor = calibration["component_support_floor"] + args.support_margin
    boundary_floor = calibration["component_boundary_floor"] + args.boundary_margin
    large_area = max(args.large_area_px, int(round(mask.size * args.large_area_ratio)))
    min_area = max(args.min_component_area, calibration["small_area_floor"])

    keep = np.zeros_like(mask, dtype=bool)
    removed_components = 0
    removed_pixels = 0
    for comp in comps:
        comp_mask = labels == comp["id"]
        area = comp["area"]
        support_ok = comp["support"] >= support_floor
        boundary_ok = comp["boundary_support"] >= boundary_floor
        large_ok = area >= large_area
        tiny_bad = area < min_area and not (support_ok or boundary_ok)
        unsupported_small = (not support_ok and not boundary_ok) and area < large_area
        if tiny_bad or unsupported_small:
            removed_components += 1
            removed_pixels += area
            continue
        keep |= comp_mask

    if args.close_kernel > 1 and keep.any():
        k = np.ones((args.close_kernel, args.close_kernel), dtype=np.uint8)
        keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)

    _, after = ndimage.label(keep.astype(np.uint8), structure=np.ones((3, 3), dtype=np.uint8))
    return keep, {
        "components_before": int(len(comps)),
        "components_after": int(after),
        "removed_components": int(removed_components),
        "removed_pixels": int(removed_pixels),
        "removed_ratio": float(removed_pixels / max(1, int(mask.sum()))),
    }


def reset_dir(path):
    if path.exists():
        shutil.rmtree(path)
    (path / "MuralDH" / "images").mkdir(parents=True, exist_ok=True)
    (path / "MuralDH" / "masks").mkdir(parents=True, exist_ok=True)
    (path / "MuralDH" / "splits").mkdir(parents=True, exist_ok=True)


def link_or_copy(src, dst, copy_files=False):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_files:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def materialize_common_files(root, out_root, copy_files=False):
    src_img = root / "MuralDH" / "images"
    src_mask = root / "MuralDH" / "masks"
    dst_img = out_root / "MuralDH" / "images"
    dst_mask = out_root / "MuralDH" / "masks"
    for p in src_img.iterdir():
        if p.is_file():
            link_or_copy(p, dst_img / p.name, copy_files=copy_files)
    for p in src_mask.iterdir():
        if p.is_file():
            link_or_copy(p, dst_mask / p.name, copy_files=copy_files)


def write_split(out_root, split, ids):
    path = out_root / "MuralDH" / "splits" / f"{split}.txt"
    path.write_text("\n".join(ids) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--train-split", default="train_pseudo")
    parser.add_argument("--labeled-split", default="train_label_10")
    parser.add_argument("--select-keep", type=int, default=400)
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--support-percentile", type=float, default=10.0)
    parser.add_argument("--support-margin", type=float, default=0.00)
    parser.add_argument("--boundary-margin", type=float, default=0.00)
    parser.add_argument("--min-component-area", type=int, default=24)
    parser.add_argument("--large-area-ratio", type=float, default=0.003)
    parser.add_argument("--large-area-px", type=int, default=900)
    parser.add_argument("--close-kernel", type=int, default=0)
    parser.add_argument("--copy-files", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    out_root = Path(args.out_root)
    reset_dir(out_root)
    materialize_common_files(root, out_root, copy_files=args.copy_files)

    calibration = calibrate(root, args.labeled_split, args.support_percentile, args.min_component_area)
    train_ids = read_ids(root, args.train_split)
    labeled_ids = [sid for sid in train_ids if not sid.startswith("pseudo_")]
    pseudo_ids = [sid for sid in train_ids if sid.startswith("pseudo_")]

    rows = []
    for sid in tqdm(pseudo_ids, desc="expert-prior-filter"):
        img = Image.open(image_path(root, sid)).convert("RGB")
        prior = expert_prior(img)
        original = load_mask(mask_path(root, sid))
        labels, comps = component_stats(original, prior)
        score_before = mask_prior_score(original, prior, comps)
        if args.no_prune:
            refined = original.copy()
            prune_stats = {
                "components_before": int(len(comps)),
                "components_after": int(len(comps)),
                "removed_components": 0,
                "removed_pixels": 0,
                "removed_ratio": 0.0,
            }
        else:
            refined, prune_stats = prune_mask(original, prior, calibration, args)
        _, comps_after = component_stats(refined, prior)
        score_after = mask_prior_score(refined, prior, comps_after)
        if not args.no_prune:
            out_mask = out_root / "MuralDH" / "masks" / f"{sid}.png"
            if out_mask.exists() or out_mask.is_symlink():
                out_mask.unlink()
            Image.fromarray((refined.astype(np.uint8) * 255)).save(out_mask)
        rows.append(
            {
                "id": sid,
                "score_before": score_before,
                "score_after": score_after,
                "select_score": score_after - 0.10 * prune_stats["removed_ratio"],
                "fg_ratio_before": float(original.mean()),
                "fg_ratio_after": float(refined.mean()),
                **prune_stats,
            }
        )

    selected = sorted(rows, key=lambda r: r["select_score"], reverse=True)[: args.select_keep]
    selected_ids = [r["id"] for r in selected]
    write_split(out_root, args.train_split, labeled_ids + selected_ids)
    write_split(out_root, args.labeled_split, read_ids(root, args.labeled_split))
    for split in ["val", "test"]:
        write_split(out_root, split, read_ids(root, split))

    fieldnames = [
        "id",
        "score_before",
        "score_after",
        "select_score",
        "fg_ratio_before",
        "fg_ratio_after",
        "components_before",
        "components_after",
        "removed_components",
        "removed_pixels",
        "removed_ratio",
    ]
    with (out_root / "expert_prior_filter_manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "root": str(root),
        "out_root": str(out_root),
        "labeled": len(labeled_ids),
        "pseudo_in": len(pseudo_ids),
        "pseudo_selected": len(selected_ids),
        "prune_enabled": not args.no_prune,
        "select_keep": args.select_keep,
        "calibration": calibration,
        "mean_removed_ratio_all": float(np.mean([r["removed_ratio"] for r in rows])) if rows else 0.0,
        "mean_removed_ratio_selected": float(np.mean([r["removed_ratio"] for r in selected])) if selected else 0.0,
        "mean_score_before_selected": float(np.mean([r["score_before"] for r in selected])) if selected else 0.0,
        "mean_score_after_selected": float(np.mean([r["score_after"] for r in selected])) if selected else 0.0,
        "train_pseudo_count": len(labeled_ids) + len(selected_ids),
    }
    (out_root / "expert_prior_filter_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
