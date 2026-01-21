"""Prepare BUSI + BUS-BRA for the USF-GAL codebase.

This repository's dataset loader expects a CSV with:
    image_path,label,domain,split
where image_path is *relative* to a root_dir you pass to --root.

This script:
  1) Reads BUSI from Dataset_BUSI_with_GT/{benign,malignant,normal}
     and ignores *_mask*.png files.
  2) Reads BUS-BRA from BUSBRA/Images and BUSBRA/bus_data*.csv
     to get the pathology label per case.
  3) Creates stratified train/val/test splits **within each domain**.
     For BUS-BRA, it does a group (patient/case) split by the numeric
     case ID extracted from filenames like bus_0001-l.png.
  4) Copies (or symlinks) only the ultrasound images into:
        <out>/images/<domain>/<label>/<filename>
     and writes <out>/metadata.csv.

Example:
  python scripts/prepare_usf_gal_metadata.py \
    --busi /data/Dataset_BUSI_with_GT \
    --busbra /data/BUSBRA \
    --out /data/usf_gal_data \
    --binary \
    --seed 42

Then run:
  python -m usf_gal.main_al \
    --csv /data/usf_gal_data/metadata.csv \
    --root /data/usf_gal_data/images \
    --wandb-mode disabled

Notes:
  - If you want 3-way classification, omit --binary.
  - If your BUS-BRA metadata uses different column names, the script tries
    multiple common alternatives (Pathology/Histology/Label, ID/Case, etc.).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


# ------------------------------
# Helpers
# ------------------------------

LABEL_CANON = {
    "benign": "benign",
    "malignant": "malignant",
    "normal": "normal",
}


def _norm_label(x: str) -> str:
    s = str(x).strip().lower()
    # common variants
    s = s.replace("-", " ").replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    if s in ("b", "benign"):
        return "benign"
    if s in ("m", "malignant"):
        return "malignant"
    if s in ("n", "normal"):
        return "normal"
    # sometimes "benigno/maligno" etc.
    if "benign" in s:
        return "benign"
    if "malig" in s:
        return "malignant"
    if "normal" in s:
        return "normal"
    return s


def _is_image_file(p: Path) -> bool:
    return p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _is_mask_file(p: Path) -> bool:
    name = p.name.lower()
    return "mask" in name or name.endswith("_gt.png") or name.endswith("_gt.jpg")


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _compute_split_counts(n: int, fracs: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """Convert fractions into integer counts that sum to n.

    Uses a floor + remainder distribution scheme.
    """
    train_f, val_f, test_f = fracs
    if n <= 0:
        return 0, 0, 0

    desired = np.array([train_f, val_f, test_f], dtype=float) * float(n)
    base = np.floor(desired).astype(int)
    remainder = n - int(base.sum())
    # distribute leftover by largest fractional parts
    frac = desired - np.floor(desired)
    order = np.argsort(-frac)
    for i in order[:remainder]:
        base[int(i)] += 1

    train_n, val_n, test_n = map(int, base.tolist())

    # guardrails: if a split fraction is >0 but got 0, try to steal from train
    def _ensure_nonzero(target_name: str, target_n: int) -> int:
        return target_n

    if val_f > 0 and val_n == 0 and train_n > 1:
        val_n += 1
        train_n -= 1
    if test_f > 0 and test_n == 0 and train_n > 1:
        test_n += 1
        train_n -= 1

    # If due to adjustments sum drifted, fix by correcting train.
    drift = (train_n + val_n + test_n) - n
    train_n -= drift

    # Final clamps
    if train_n < 0:
        train_n = 0
    if val_n < 0:
        val_n = 0
    if test_n < 0:
        test_n = 0
    # Re-fix if needed
    total = train_n + val_n + test_n
    if total != n:
        train_n += (n - total)

    return train_n, val_n, test_n


def _assign_splits_stratified(
    df: pd.DataFrame,
    label_col: str,
    seed: int,
    fracs: Tuple[float, float, float],
    group_col: Optional[str] = None,
) -> pd.DataFrame:
    """Assign split column (train/val/test) stratified by label.

    If group_col is provided, splitting is done on unique groups.
    """
    rng = np.random.default_rng(seed)

    df = df.copy()
    df["split"] = "train"  # default

    if group_col is None:
        # split at row level
        for lbl, sub in df.groupby(label_col):
            idx = sub.index.to_numpy()
            rng.shuffle(idx)
            n = len(idx)
            train_n, val_n, test_n = _compute_split_counts(n, fracs)
            train_idx = idx[:train_n]
            val_idx = idx[train_n : train_n + val_n]
            test_idx = idx[train_n + val_n : train_n + val_n + test_n]
            df.loc[train_idx, "split"] = "train"
            df.loc[val_idx, "split"] = "val"
            df.loc[test_idx, "split"] = "test"
        return df

    # group-level split
    groups = (
        df[[group_col, label_col]]
        .drop_duplicates(subset=[group_col])
        .reset_index(drop=True)
    )

    # sanity: each group should map to one label
    dup = df.groupby(group_col)[label_col].nunique()
    bad_groups = dup[dup > 1]
    if len(bad_groups) > 0:
        # If this happens, we fall back to row-level stratified splitting.
        # (Better to proceed than silently leak.)
        return _assign_splits_stratified(df, label_col=label_col, seed=seed, fracs=fracs, group_col=None)

    group2split: Dict[str, str] = {}
    for lbl, sub in groups.groupby(label_col):
        g = sub[group_col].astype(str).to_numpy()
        rng.shuffle(g)
        n = len(g)
        train_n, val_n, test_n = _compute_split_counts(n, fracs)
        train_g = g[:train_n]
        val_g = g[train_n : train_n + val_n]
        test_g = g[train_n + val_n : train_n + val_n + test_n]
        for gg in train_g:
            group2split[str(gg)] = "train"
        for gg in val_g:
            group2split[str(gg)] = "val"
        for gg in test_g:
            group2split[str(gg)] = "test"

    df["split"] = df[group_col].astype(str).map(group2split)

    # any missing due to edge-cases -> train
    df["split"] = df["split"].fillna("train")
    return df


# ------------------------------
# BUSI
# ------------------------------


def load_busi(busi_dir: Path, domain_name: str, keep_normal: bool) -> pd.DataFrame:
    rows = []
    for label in ("benign", "malignant", "normal"):
        if label == "normal" and not keep_normal:
            continue
        class_dir = busi_dir / label
        if not class_dir.exists():
            continue
        for p in sorted(class_dir.rglob("*")):
            if not p.is_file() or not _is_image_file(p) or _is_mask_file(p):
                continue
            rows.append(
                {
                    "source_path": str(p),
                    "label": label,
                    "domain": domain_name,
                    "group_id": f"BUSI::{label}::{p.name}",
                }
            )

    if not rows:
        raise RuntimeError(
            f"No BUSI images found under '{busi_dir}'. Expected e.g. {busi_dir}/benign/*.png (excluding *_mask*.png)."
        )

    return pd.DataFrame(rows)


# ------------------------------
# BUS-BRA
# ------------------------------


def _find_first_existing(parent: Path, candidates: List[str]) -> Optional[Path]:
    for c in candidates:
        p = parent / c
        if p.exists():
            return p
    return None


def _pick_busbra_csv(busbra_dir: Path) -> Path:
    # Prefer common names
    preferred = [
        "bus_data_clean.csv",
        "Bus_data_clean.csv",
        "bus_data.csv",
        "Bus_data.csv",
        "busdata.csv",
    ]
    p = _find_first_existing(busbra_dir, preferred)
    if p is not None:
        return p

    # Fallback: any csv that contains 'bus' and 'data'
    csvs = sorted(busbra_dir.glob("*.csv"))
    if csvs:
        # heuristic: prefer files with 'data' in name
        csvs2 = [x for x in csvs if "data" in x.name.lower()]
        return (csvs2[0] if csvs2 else csvs[0])

    raise RuntimeError(
        f"Could not find BUS-BRA metadata CSV in '{busbra_dir}'. Expected something like bus_data.csv or bus_data_clean.csv."
    )


def _guess_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = list(df.columns)
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    # fuzzy contains
    for cand in candidates:
        for c in cols:
            if cand.lower() in c.lower():
                return c
    return None


def load_busbra(busbra_dir: Path, domain_name: str) -> pd.DataFrame:
    images_dir = _find_first_existing(busbra_dir, ["Images", "images", "IMG", "img"]) 
    if images_dir is None:
        raise RuntimeError(f"Could not find BUS-BRA Images folder under '{busbra_dir}'.")

    meta_csv = _pick_busbra_csv(busbra_dir)
    meta = pd.read_csv(meta_csv)

    id_col = _guess_column(meta, ["id", "ID", "case", "Case", "patient", "Patient"]) 
    label_col = _guess_column(meta, ["pathology", "Pathology", "label", "Label", "class", "Class", "histology", "Histology"]) 

    if id_col is None or label_col is None:
        raise RuntimeError(
            f"Could not infer ID/label columns from {meta_csv}. Columns found: {list(meta.columns)}\n"
            f"Tried ID candidates: id/ID/case/Case/patient. Tried label candidates: Pathology/Histology/Label/Class."
        )

    # Normalize mapping
    meta = meta[[id_col, label_col]].copy()
    meta[id_col] = meta[id_col].astype(str).str.strip().str.lower()
    meta[label_col] = meta[label_col].map(_norm_label)

    id_to_label: Dict[str, str] = dict(zip(meta[id_col].tolist(), meta[label_col].tolist()))

    # iterate images
    rows = []
    pattern = re.compile(r"bus[_-]?(\d+)")
    for p in sorted(images_dir.glob("*")):
        if not p.is_file() or not _is_image_file(p) or _is_mask_file(p):
            continue
        m = pattern.search(p.stem.lower())
        if not m:
            continue
        case_id_num = m.group(1)                 # e.g. "0001"
        case_id = case_id_num.lstrip("0") or "0" # e.g. "1"
        stem = p.stem                            # e.g. "bus_0001-l"

        # Try common ID formats used in BUS-BRA CSVs
        candidate_keys = [
            stem,                    # "bus_0001-l"  <-- matches BUS-BRA CSV in many releases
            stem.lower(),
            stem.replace("-", "_"),
            f"bus_{case_id_num}",    # "bus_0001"
            case_id_num,             # "0001"
            case_id,                 # "1"
            f"{stem}.png",           # "bus_0001-l.png" (if CSV stores filenames)
        ]

        label = None
        for k in candidate_keys:
            if k in id_to_label:
                label = id_to_label[k]
                break

        if label is None:
            continue

        rows.append(
            {
                "source_path": str(p),
                "label": LABEL_CANON.get(label, label),
                "domain": domain_name,
                "group_id": str(case_id),
            }
        )

    if not rows:
        raise RuntimeError(
            f"No BUS-BRA images were matched with labels using {meta_csv}.\n"
            f"Check that bus_XXXX*.png case IDs correspond to the '{id_col}' column in the CSV, and that '{label_col}' contains benign/malignant." 
        )

    return pd.DataFrame(rows)


# ------------------------------
# Output
# ------------------------------


def materialize_images(
    df: pd.DataFrame,
    out_images_dir: Path,
    mode: str,
) -> pd.DataFrame:
    """Copy/symlink images to out_images_dir and set image_path."""
    assert mode in {"copy", "symlink"}
    df = df.copy()

    rel_paths = []
    for i, row in df.iterrows():
        src = Path(row["source_path"]).expanduser().resolve()
        domain = str(row["domain"])
        label = str(row["label"])
        fname = src.name

        rel = Path(domain) / label / fname
        dst = out_images_dir / rel
        _safe_mkdir(dst.parent)

        if not dst.exists():
            if mode == "copy":
                shutil.copy2(src, dst)
            else:
                # use relative symlink if possible
                try:
                    os.symlink(os.path.relpath(src, start=dst.parent), dst)
                except FileExistsError:
                    pass
                except OSError:
                    # fallback to absolute symlink
                    try:
                        os.symlink(str(src), str(dst))
                    except FileExistsError:
                        pass

        rel_paths.append(str(rel).replace("\\", "/"))

    df["image_path"] = rel_paths
    return df


def build_metadata(
    busi_dir: Path,
    busbra_dir: Path,
    out_dir: Path,
    seed: int,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    binary: bool,
    copy_mode: str,
    busi_domain: str,
    busbra_domain: str,
) -> Path:
    fracs = (train_frac, val_frac, test_frac)

    # 1) Load
    busi_df = load_busi(busi_dir=busi_dir, domain_name=busi_domain, keep_normal=(not binary))
    busbra_df = load_busbra(busbra_dir=busbra_dir, domain_name=busbra_domain)

    if binary:
        busi_df = busi_df[busi_df["label"].isin(["benign", "malignant"])].reset_index(drop=True)
        busbra_df = busbra_df[busbra_df["label"].isin(["benign", "malignant"])].reset_index(drop=True)

    # 2) Splits within each domain
    busi_df = _assign_splits_stratified(
        busi_df, label_col="label", seed=seed, fracs=fracs, group_col=None
    )
    busbra_df = _assign_splits_stratified(
        busbra_df, label_col="label", seed=seed, fracs=fracs, group_col="group_id"
    )

    df = pd.concat([busi_df, busbra_df], ignore_index=True)

    # 3) Materialize images
    out_images_dir = out_dir / "images"
    _safe_mkdir(out_images_dir)
    df = materialize_images(df, out_images_dir=out_images_dir, mode=copy_mode)

    # 4) Final CSV
    meta = df[["image_path", "label", "domain", "split"]].copy()

    out_csv = out_dir / "metadata.csv"
    _safe_mkdir(out_dir)
    meta.to_csv(out_csv, index=False)

    # 5) Print a quick summary
    print("\n=== Dataset summary ===")
    print(meta.groupby(["domain", "label", "split"]).size().rename("count").reset_index().to_string(index=False))
    print(f"\nWrote: {out_csv}")
    print(f"Images root: {out_images_dir}")

    return out_csv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare BUSI + BUS-BRA for USF-GAL.")
    p.add_argument("--busi", type=str, required=True, help="Path to Dataset_BUSI_with_GT directory")
    p.add_argument("--busbra", type=str, required=True, help="Path to BUSBRA directory")
    p.add_argument("--out", type=str, required=True, help="Output directory (will create images/ and metadata.csv)")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-frac", type=float, default=0.7)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.2)

    p.add_argument("--binary", action="store_true", help="Keep only benign/malignant (drop normal from BUSI).")
    p.add_argument("--copy-mode", choices=["copy", "symlink"], default="copy")

    p.add_argument("--busi-domain", type=str, default="BUSI")
    p.add_argument("--busbra-domain", type=str, default="BUS-BRA")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    train_frac = float(args.train_frac)
    val_frac = float(args.val_frac)
    test_frac = float(args.test_frac)
    s = train_frac + val_frac + test_frac
    if not np.isclose(s, 1.0):
        raise SystemExit(f"Split fractions must sum to 1.0 (got {s}).")

    out_csv = build_metadata(
        busi_dir=Path(args.busi),
        busbra_dir=Path(args.busbra),
        out_dir=Path(args.out),
        seed=int(args.seed),
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        binary=bool(args.binary),
        copy_mode=str(args.copy_mode),
        busi_domain=str(args.busi_domain),
        busbra_domain=str(args.busbra_domain),
    )


if __name__ == "__main__":
    main()
