#!/usr/bin/env python3
import argparse
import csv
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class Sample:
    sid: str
    dataset: str
    source_image: Path
    source_mask: Path | None
    split: str
    subset: str = ""
    original_id: str = ""


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_lines(path: Path, rows: list[str]) -> None:
    ensure_dir(path.parent)
    path.write_text("\n".join(rows) + ("\n" if rows else ""))


def image_files(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def find_by_stem(path: Path, stem: str) -> Path | None:
    for ext in sorted(IMG_EXTS):
        p = path / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def save_binary_mask(src: Path, dst: Path) -> dict:
    ensure_dir(dst.parent)
    arr = np.array(Image.open(src))
    if arr.ndim == 3:
        arr = arr.max(axis=2)
    out = (arr > 0).astype(np.uint8) * 255
    Image.fromarray(out, mode="L").save(dst)
    return {
        "width": int(out.shape[1]),
        "height": int(out.shape[0]),
        "positive_ratio": float((out > 0).mean()),
        "empty": bool((out > 0).sum() == 0),
    }


def link_or_copy_image(src: Path, dst: Path, copy_images: bool) -> dict:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_images:
        im = Image.open(src).convert("RGB")
        im.save(dst)
    else:
        dst.symlink_to(src.resolve())
        im = Image.open(src)
    return {"width": int(im.size[0]), "height": int(im.size[1]), "mode": im.mode}


def grouped_low_label(ids: list[str], ratios: list[int], seed: int, group_fn=None) -> dict[int, list[str]]:
    ids = sorted(ids)
    if group_fn is None:
        rnd = random.Random(seed)
        shuffled = ids[:]
        rnd.shuffle(shuffled)
        return {r: sorted(shuffled[: max(1, round(len(ids) * r / 100))]) for r in ratios}

    groups: dict[str, list[str]] = {}
    for sid in ids:
        groups.setdefault(group_fn(sid), []).append(sid)
    selected = {}
    rnd = random.Random(seed)
    for r in ratios:
        picks = []
        for g, members in sorted(groups.items()):
            members = sorted(members)
            k = max(1, round(len(members) * r / 100))
            tmp = members[:]
            rnd.shuffle(tmp)
            picks.extend(tmp[:k])
        selected[r] = sorted(picks)
    return selected


def nested_low_label(ids: list[str], ratios: list[int], seed: int) -> dict[int, list[str]]:
    ids = sorted(ids)
    if not ids:
        return {r: [] for r in ratios}
    rnd = random.Random(seed)
    shuffled = ids[:]
    rnd.shuffle(shuffled)
    selected = {}
    for ratio in sorted(ratios):
        k = max(1, round(len(ids) * ratio / 100))
        selected[ratio] = sorted(shuffled[:k])
    return selected


def stratified_nested_low_label(
    ids: list[str],
    ratios: list[int],
    seed: int,
    positive_ratio_by_id: dict[str, float],
    bins: int = 4,
) -> dict[int, list[str]]:
    ids = sorted(ids)
    if not ids:
        return {r: [] for r in ratios}

    positives = [sid for sid in ids if positive_ratio_by_id.get(sid, 0.0) > 0]
    empties = [sid for sid in ids if positive_ratio_by_id.get(sid, 0.0) <= 0]
    positives = sorted(positives, key=lambda sid: (positive_ratio_by_id.get(sid, 0.0), sid))

    groups = []
    if positives:
        for group in np.array_split(positives, min(bins, len(positives))):
            groups.append([str(sid) for sid in group.tolist()])
    if empties:
        groups.append(sorted(empties))

    rnd = random.Random(seed)
    ordered = []
    for group in groups:
        tmp = list(group)
        rnd.shuffle(tmp)
        ordered.append(tmp)

    selected = {}
    for ratio in sorted(ratios):
        target = max(1, round(len(ids) * ratio / 100))
        picks = []
        for group in ordered:
            k = round(len(group) * ratio / 100)
            if k == 0 and len(group) > 0 and target >= len(groups):
                k = 1
            picks.extend(group[:k])
        if len(picks) < target:
            seen = set(picks)
            fill_pool = [sid for group in ordered for sid in group if sid not in seen]
            picks.extend(fill_pool[: target - len(picks)])
        elif len(picks) > target:
            picks = picks[:target]
        selected[ratio] = sorted(picks)
    return selected


def split_train_val(ids: list[str], val_ratio: float, seed: int) -> tuple[list[str], list[str]]:
    ids = sorted(ids)
    rnd = random.Random(seed)
    shuffled = ids[:]
    rnd.shuffle(shuffled)
    n_val = max(1, round(len(ids) * val_ratio))
    val = sorted(shuffled[:n_val])
    train = sorted(shuffled[n_val:])
    return train, val


def write_dataset_splits(
    out_root: Path,
    dataset: str,
    train_ids: list[str],
    val_ids: list[str],
    test_ids: list[str],
    low_label_pool: list[str],
    seed: int,
    group_fn=None,
    low_label_ids_by_ratio: dict[int, list[str]] | None = None,
) -> dict:
    split_dir = out_root / dataset / "splits"
    write_lines(split_dir / "train.txt", train_ids)
    write_lines(split_dir / "val.txt", val_ids)
    write_lines(split_dir / "test.txt", test_ids)
    selected = low_label_ids_by_ratio or grouped_low_label(low_label_pool, [5, 10, 20], seed, group_fn=group_fn)
    for ratio, ids in selected.items():
        write_lines(split_dir / f"train_label_{ratio}.txt", ids)
        unlabeled = sorted(set(low_label_pool) - set(ids))
        write_lines(split_dir / f"train_unlabeled_{100-ratio}.txt", unlabeled)
    return {
        "train": len(train_ids),
        "val": len(val_ids),
        "test": len(test_ids),
        "low_label_pool": len(low_label_pool),
        **{f"train_label_{r}": len(ids) for r, ids in selected.items()},
    }


def process_pairs(
    out_root: Path,
    dataset: str,
    pairs: list[tuple[Path, Path, str, str, str]],
    copy_images: bool,
) -> tuple[list[dict], dict]:
    images_dir = out_root / dataset / "images"
    masks_dir = out_root / dataset / "masks"
    records = []
    stats = {"empty_masks": 0, "positive_ratios": []}
    for idx, (img, mask, split, subset, original_id) in enumerate(pairs, 1):
        sid = f"{dataset.lower()}_{idx:06d}"
        img_dst = images_dir / f"{sid}{img.suffix.lower()}"
        mask_dst = masks_dir / f"{sid}.png"
        im_info = link_or_copy_image(img, img_dst, copy_images)
        mask_info = save_binary_mask(mask, mask_dst)
        stats["empty_masks"] += int(mask_info["empty"])
        stats["positive_ratios"].append(mask_info["positive_ratio"])
        records.append(
            {
                "id": sid,
                "dataset": dataset,
                "split": split,
                "subset": subset,
                "image": str(img_dst),
                "mask": str(mask_dst),
                "source_image": str(img),
                "source_mask": str(mask),
                "original_id": original_id,
                **{f"image_{k}": v for k, v in im_info.items()},
                **{f"mask_{k}": v for k, v in mask_info.items()},
            }
        )
    ratios = stats["positive_ratios"]
    stats.update(
        {
            "count": len(records),
            "positive_ratio_mean": float(np.mean(ratios)) if ratios else 0.0,
            "positive_ratio_median": float(np.median(ratios)) if ratios else 0.0,
            "positive_ratio_min": float(np.min(ratios)) if ratios else 0.0,
            "positive_ratio_max": float(np.max(ratios)) if ratios else 0.0,
        }
    )
    stats.pop("positive_ratios", None)
    return records, stats


def muraldh_pairs(root: Path) -> list[tuple[Path, Path, str, str, str]]:
    base = root / "Mural_seg"
    pairs = []
    for split in ["train", "test"]:
        img_dir = base / split / "images"
        mask_dir = base / split / "labels"
        for img in image_files(img_dir):
            mask = mask_dir / f"{img.stem}.png"
            if mask.exists():
                pairs.append((img, mask, split, "", img.stem))
    return pairs


def yunnan_pairs(root: Path) -> list[tuple[Path, Path, str, str, str]]:
    pairs = []
    for split in ["train", "val", "test"]:
        img_dir = root / "our_Images" / split
        mask_dir = root / "Binary_our_masks" / split
        for img in image_files(img_dir):
            # YMDA public subset stores true binary masks as PNG. Some test JPG
            # files in Binary_our_masks are not masks and must not be matched.
            mask = mask_dir / f"{img.stem}.png"
            if mask.exists():
                pairs.append((img, mask, split, "", img.stem))
    return pairs


def artefact_pairs(root: Path, seed: int) -> list[tuple[Path, Path, str, str, str]]:
    img_dir = root / "extracted" / "image"
    mask_dir = root / "extracted" / "annotation"
    raw = []
    for img in image_files(img_dir):
        mask = mask_dir / f"{img.stem}.png"
        if mask.exists():
            raw.append((img, mask, "source", "", img.stem))
    rnd = random.Random(seed)
    rnd.shuffle(raw)
    n = len(raw)
    n_val = max(1, round(n * 0.1))
    n_test = max(1, round(n * 0.1))
    out = []
    for i, item in enumerate(raw):
        split = "val" if i < n_val else "test" if i < n_val + n_test else "train"
        out.append((item[0], item[1], split, "", item[4]))
    return sorted(out, key=lambda x: x[4])


def rasterize_artinsight_json(json_path: Path, image_dir: Path, mask_out_dir: Path) -> list[tuple[Path, Path, str, str, str]]:
    data = json.loads(json_path.read_text())
    split = "train" if "train" in json_path.name else "test"
    subset = json_path.name.replace("_train.json", "").replace("_test.json", "")
    pairs = []
    ensure_dir(mask_out_dir)
    for _, item in sorted(data.items()):
        filename = item["filename"]
        img = image_dir / filename
        if not img.exists():
            continue
        width, height = Image.open(img).size
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        regions = item.get("regions", {})
        if isinstance(regions, list):
            iterable = regions
        else:
            iterable = regions.values()
        for region in iterable:
            shape = region.get("shape_attributes", {})
            if shape.get("name") != "polygon":
                continue
            xs = shape.get("all_points_x", [])
            ys = shape.get("all_points_y", [])
            if len(xs) >= 3 and len(xs) == len(ys):
                draw.polygon(list(zip(xs, ys)), fill=255)
        mask_path = mask_out_dir / f"{subset}_{Path(filename).stem}.png"
        mask.save(mask_path)
        pairs.append((img, mask_path, split, subset, f"{subset}/{Path(filename).stem}"))
    return pairs


def artinsight_pairs(root: Path, temp_root: Path) -> list[tuple[Path, Path, str, str, str]]:
    pairs = []
    for subset in ["stucco", "lpl"]:
        for split in ["train", "test"]:
            d = root / subset / split
            js = d / f"{subset}_{split}.json"
            if js.exists():
                pairs.extend(rasterize_artinsight_json(js, d, temp_root / subset / split))
    return pairs


def add_unlabeled_mural512(out_root: Path, raw_root: Path, manifest_rows: list[dict], copy_images: bool) -> dict:
    dataset = "MuralDH"
    labeled_names = {Path(r["source_image"]).name for r in manifest_rows if r["dataset"] == dataset}
    files = [p for p in image_files(raw_root / "Mural512") if p.name not in labeled_names]
    unlabeled_dir = out_root / dataset / "unlabeled"
    ids = []
    for idx, img in enumerate(files, 1):
        sid = f"muraldh_unlabeled_{idx:06d}"
        dst = unlabeled_dir / f"{sid}{img.suffix.lower()}"
        link_or_copy_image(img, dst, copy_images)
        ids.append(sid)
    write_lines(out_root / dataset / "splits" / "unlabeled_mural512.txt", ids)
    return {"unlabeled_mural512": len(ids)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heritage-root", default="./data")
    ap.add_argument("--output", default="./data/processed_mural_damage_v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--copy-images", action="store_true", help="Copy/convert RGB images instead of symlinking originals.")
    args = ap.parse_args()

    heritage = Path(args.heritage_root)
    out_root = Path(args.output)
    if out_root.exists() and args.overwrite:
        shutil.rmtree(out_root)
    ensure_dir(out_root)

    datasets = {
        "MuralDH": muraldh_pairs(heritage / "MuralDH_datasets"),
        "Yunnan": yunnan_pairs(heritage / "Yunnan Murals_datasaets"),
        "ARTeFACT": artefact_pairs(heritage / "ARTeFACT_datasets", args.seed),
    }
    temp_art = out_root / "_tmp_artinsight_masks"
    datasets["ArtInsight"] = artinsight_pairs(heritage / "ArtInsight_datasets", temp_art)

    all_rows = []
    all_meta = {"seed": args.seed, "output": str(out_root), "datasets": {}}
    for dataset, pairs in datasets.items():
        rows, stats = process_pairs(out_root, dataset, pairs, args.copy_images)
        all_rows.extend(rows)
        positive_ratio_by_id = {r["id"]: float(r["mask_positive_ratio"]) for r in rows}
        by_split = {}
        for split in ["train", "val", "test"]:
            by_split[split] = sorted(r["id"] for r in rows if r["split"] == split)

        if dataset == "MuralDH":
            train_full = by_split["train"]
            train_ids, val_ids = split_train_val(train_full, 0.1, args.seed)
            test_ids = by_split["test"]
            low_label_ids = stratified_nested_low_label(train_ids, [5, 10, 20], args.seed, positive_ratio_by_id)
            split_stats = write_dataset_splits(
                out_root,
                dataset,
                train_ids,
                val_ids,
                test_ids,
                train_ids,
                args.seed,
                low_label_ids_by_ratio=low_label_ids,
            )
        elif dataset == "Yunnan":
            low_label_ids = nested_low_label(by_split["train"], [5, 10, 20], args.seed)
            split_stats = write_dataset_splits(
                out_root, dataset, by_split["train"], by_split["val"], by_split["test"], by_split["train"], args.seed,
                low_label_ids_by_ratio=low_label_ids,
            )
        elif dataset == "ARTeFACT":
            low_label_ids = nested_low_label(by_split["train"], [5, 10, 20], args.seed)
            split_stats = write_dataset_splits(
                out_root,
                dataset,
                by_split["train"],
                by_split["val"],
                by_split["test"],
                by_split["train"],
                args.seed,
                low_label_ids_by_ratio=low_label_ids,
            )
        else:
            low_label_ids = nested_low_label(by_split["train"], [5, 10, 20], args.seed)
            split_stats = write_dataset_splits(
                out_root,
                dataset,
                by_split["train"],
                [],
                by_split["test"],
                by_split["train"],
                args.seed,
                low_label_ids_by_ratio=low_label_ids,
            )

        stats["splits"] = split_stats
        (out_root / dataset / "meta.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        all_meta["datasets"][dataset] = stats

    mural_unlabeled = add_unlabeled_mural512(out_root, heritage / "MuralDH_datasets", all_rows, args.copy_images)
    all_meta["datasets"]["MuralDH"].update(mural_unlabeled)
    (out_root / "MuralDH" / "meta.json").write_text(json.dumps(all_meta["datasets"]["MuralDH"], indent=2, ensure_ascii=False))

    if temp_art.exists():
        shutil.rmtree(temp_art)

    fields = sorted({k for row in all_rows for k in row.keys()})
    with (out_root / "all_manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    (out_root / "meta.json").write_text(json.dumps(all_meta, indent=2, ensure_ascii=False))
    print(json.dumps(all_meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
