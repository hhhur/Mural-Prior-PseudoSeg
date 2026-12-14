import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(path):
    return sorted([p for p in Path(path).iterdir() if p.is_file() and p.suffix.lower() in EXTS])


def find_match(root, pred_path, index, gt_files, mode):
    if mode == "order":
        return gt_files[index] if index < len(gt_files) else None
    for ext in EXTS:
        p = Path(root) / f"{pred_path.stem}{ext}"
        if p.exists():
            return p
    return None


def metrics(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    inter = tp
    union = tp + fp + fn
    iou = inter / union if union > 0 else 1.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return iou, dice, precision, recall, tp, fp, fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--match", choices=["name", "order"], default="name")
    args = parser.parse_args()

    pred_files = list_images(args.pred_dir)
    gt_files = list_images(args.gt_dir)
    thresholds = [i / 100 for i in range(5, 100, 5)]
    rows = []
    for threshold in thresholds:
        per = []
        total_tp = total_fp = total_fn = 0
        for idx, pred_path in enumerate(pred_files):
            gt_path = find_match(args.gt_dir, pred_path, idx, gt_files, args.match)
            if gt_path is None:
                continue
            prob = np.asarray(Image.open(pred_path).convert("L"), dtype=np.float32) / 255.0
            gt = np.asarray(Image.open(gt_path).convert("L"), dtype=np.uint8) > 127
            if prob.shape != gt.shape:
                prob = np.asarray(Image.open(pred_path).convert("L").resize((gt.shape[1], gt.shape[0])), dtype=np.float32) / 255.0
            iou, dice, precision, recall, tp, fp, fn = metrics(prob >= threshold, gt)
            per.append((iou, dice, precision, recall))
            total_tp += tp
            total_fp += fp
            total_fn += fn
        arr = np.asarray(per, dtype=np.float64)
        micro_iou = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 1.0
        micro_dice = (2 * total_tp) / (2 * total_tp + total_fp + total_fn) if (2 * total_tp + total_fp + total_fn) > 0 else 1.0
        micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 1.0
        micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 1.0
        rows.append(
            {
                "threshold": threshold,
                "macro_iou": float(arr[:, 0].mean()) if len(arr) else 0.0,
                "macro_dice": float(arr[:, 1].mean()) if len(arr) else 0.0,
                "macro_precision": float(arr[:, 2].mean()) if len(arr) else 0.0,
                "macro_recall": float(arr[:, 3].mean()) if len(arr) else 0.0,
                "micro_iou": float(micro_iou),
                "micro_dice": float(micro_dice),
                "micro_precision": float(micro_precision),
                "micro_recall": float(micro_recall),
            }
        )

    best = max(rows, key=lambda x: x["macro_iou"]) if rows else {}
    out = {"n_files": len(pred_files), "match_mode": args.match, "best_by_macro_iou": best, "all": rows}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
