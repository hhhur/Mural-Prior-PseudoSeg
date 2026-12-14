import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from scipy import ndimage
from torchvision import transforms
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1] / "legacy_code"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import models
from datasets.wrappers import build_damage_prior_from_normalized


def load_model(config_path, checkpoint_path, device):
    cfg = yaml.safe_load(open(config_path))
    model = models.make(cfg["model"]).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    clean = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(clean, strict=True)
    model.eval()
    return model


def component_count(mask):
    _, num = ndimage.label(mask.astype(np.uint8), structure=np.ones((3, 3), dtype=np.uint8))
    return int(num)


def copy_dataset(root, out_root, selected_rows, labeled_split):
    out_root = Path(out_root)
    img_out = out_root / "MuralDH" / "images"
    mask_out = out_root / "MuralDH" / "masks"
    split_out = out_root / "MuralDH" / "splits"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)
    split_out.mkdir(parents=True, exist_ok=True)

    pseudo_ids = []
    manifest_rows = []
    for row in selected_rows:
        sid = row["source_id"]
        out_id = f"pseudo_{sid}"
        pseudo_ids.append(out_id)
        img_src = root / "MuralDH" / "unlabeled" / f"{sid}.png"
        img_dst = img_out / f"{out_id}.png"
        mask_dst = mask_out / f"{out_id}.png"
        if not img_dst.exists():
            Image.open(img_src).convert("RGB").save(img_dst)
        Image.fromarray((row.pop("mask").astype(np.uint8) * 255)).save(mask_dst)
        manifest_rows.append({k: v for k, v in row.items() if k != "mask"})

    labeled_ids = [
        x.strip()
        for x in (root / "MuralDH" / "splits" / f"{labeled_split}.txt").read_text().splitlines()
        if x.strip()
    ]
    for sid in labeled_ids:
        img_src = root / "MuralDH" / "images" / f"{sid}.png"
        mask_src = root / "MuralDH" / "masks" / f"{sid}.png"
        img_dst = img_out / f"{sid}.png"
        mask_dst = mask_out / f"{sid}.png"
        if not img_dst.exists():
            Image.open(img_src).convert("RGB").save(img_dst)
        if not mask_dst.exists():
            Image.open(mask_src).convert("L").save(mask_dst)

    (split_out / "train_pseudo.txt").write_text("\n".join(labeled_ids + pseudo_ids) + "\n")
    (split_out / f"{labeled_split}.txt").write_text("\n".join(labeled_ids) + "\n")
    for split in ["val", "test"]:
        src = root / "MuralDH" / "splits" / f"{split}.txt"
        text = src.read_text()
        (split_out / f"{split}.txt").write_text(text)
        for sid in [x.strip() for x in text.splitlines() if x.strip()]:
            img_src = root / "MuralDH" / "images" / f"{sid}.png"
            mask_src = root / "MuralDH" / "masks" / f"{sid}.png"
            img_dst = img_out / f"{sid}.png"
            mask_dst = mask_out / f"{sid}.png"
            if not img_dst.exists():
                Image.open(img_src).convert("RGB").save(img_dst)
            if not mask_dst.exists():
                Image.open(mask_src).convert("L").save(mask_dst)

    fieldnames = [
        "id",
        "source_id",
        "score",
        "confidence",
        "uncertainty",
        "fg_uncertainty",
        "bg_uncertainty",
        "fg_ratio",
        "components",
    ]
    with (out_root / "pseudo_manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)


def predict(model, img, transform, device, inp_size):
    w, h = img.size
    inp = transform(img).unsqueeze(0).to(device)
    prior = build_damage_prior_from_normalized(inp[0]).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model.infer(inp, prior))[0, 0]
        prob = torch.nn.functional.interpolate(
            prob[None, None], size=(h, w), mode="bilinear", align_corners=False
        )[0, 0].detach().cpu().numpy()
    return prob


def split_list(value):
    return [x.strip() for x in value.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-configs", required=True)
    parser.add_argument("--teacher-checkpoints", required=True)
    parser.add_argument("--root", default="./data/processed_mural_damage_v1_seed2041")
    parser.add_argument("--split", default="unlabeled_mural512")
    parser.add_argument("--labeled-split", default="train_label_10")
    parser.add_argument("--out-root", default="./data/processed_mural_damage_v1_seed2041_uncertainty_pseudo_ens_top400")
    parser.add_argument("--max-images", type=int, default=1200)
    parser.add_argument("--keep", type=int, default=400)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--min-fg-ratio", type=float, default=0.002)
    parser.add_argument("--max-fg-ratio", type=float, default=0.35)
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument("--max-components", type=int, default=120)
    parser.add_argument("--uncertainty-weight", type=float, default=2.0)
    parser.add_argument("--component-weight", type=float, default=0.08)
    parser.add_argument("--inp-size", type=int, default=1008)
    args = parser.parse_args()

    teacher_configs = split_list(args.teacher_configs)
    teacher_checkpoints = split_list(args.teacher_checkpoints)
    if len(teacher_configs) != len(teacher_checkpoints):
        raise ValueError("teacher config/checkpoint counts do not match")
    if len(teacher_configs) < 2:
        raise ValueError("uncertainty ensemble needs at least two teachers")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_ = [
        load_model(config, checkpoint, device)
        for config, checkpoint in zip(teacher_configs, teacher_checkpoints)
    ]

    root = Path(args.root)
    ids = [x.strip() for x in (root / "MuralDH" / "splits" / f"{args.split}.txt").read_text().splitlines() if x.strip()]
    ids = ids[: args.max_images]

    transform = transforms.Compose([
        transforms.Resize((args.inp_size, args.inp_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    rows = []
    for sid in tqdm(ids, desc="uncertainty-pseudo"):
        img_path = root / "MuralDH" / "unlabeled" / f"{sid}.png"
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        probs = np.stack([predict(model, img, transform, device, args.inp_size) for model in models_], axis=0)
        mean_prob = probs.mean(axis=0)
        var_prob = probs.var(axis=0)
        mask = mean_prob >= args.threshold

        fg_ratio = float(mask.mean())
        if fg_ratio < args.min_fg_ratio or fg_ratio > args.max_fg_ratio:
            continue
        comp = component_count(mask)
        if comp > args.max_components:
            continue

        fg_conf = float(mean_prob[mask].mean()) if mask.any() else 0.0
        bg_conf = float((1.0 - mean_prob[~mask]).mean()) if (~mask).any() else 0.0
        conf = min(fg_conf, bg_conf)
        if conf < args.min_confidence:
            continue

        fg_unc = float(var_prob[mask].mean()) if mask.any() else 1.0
        bg_unc = float(var_prob[~mask].mean()) if (~mask).any() else 1.0
        uncertainty = 0.5 * (fg_unc + bg_unc)
        comp_penalty = min(comp / float(args.max_components), 1.0)
        score = conf - args.uncertainty_weight * uncertainty - args.component_weight * comp_penalty
        rows.append({
            "id": f"pseudo_{sid}",
            "source_id": sid,
            "score": score,
            "confidence": conf,
            "uncertainty": uncertainty,
            "fg_uncertainty": fg_unc,
            "bg_uncertainty": bg_unc,
            "fg_ratio": fg_ratio,
            "components": comp,
            "mask": mask,
        })

    selected = sorted(rows, key=lambda r: r["score"], reverse=True)[: args.keep]
    selected_copy = []
    for row in selected:
        selected_copy.append({
            "id": row["id"],
            "source_id": row["source_id"],
            "score": row["score"],
            "confidence": row["confidence"],
            "uncertainty": row["uncertainty"],
            "fg_uncertainty": row["fg_uncertainty"],
            "bg_uncertainty": row["bg_uncertainty"],
            "fg_ratio": row["fg_ratio"],
            "components": row["components"],
            "mask": row["mask"].copy(),
        })
    copy_dataset(root, args.out_root, selected_copy, args.labeled_split)
    print({
        "scanned": len(ids),
        "candidates": len(rows),
        "selected": len(selected),
        "out_root": args.out_root,
        "teachers": len(models_),
        "mean_score": float(np.mean([r["score"] for r in selected])) if selected else 0.0,
        "mean_uncertainty": float(np.mean([r["uncertainty"] for r in selected])) if selected else 0.0,
    })


if __name__ == "__main__":
    main()
