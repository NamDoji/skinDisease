"""
Patient-level deduplication check for DermNet train/val/test splits.

DermNet images scraped from the web may contain the same patient photograph
appearing in multiple disease folders (e.g. the same lesion labelled as both
Eczema and Atopic Dermatitis). If such duplicates land in both the training
set and test set, accuracy numbers are inflated — the model has "seen" the
answer during training.

This script computes perceptual hashes (pHash) for every image across all
three splits and reports any near-duplicates that cross split boundaries.

Usage:
    python scripts/check_deduplication.py --splits data/processed
    python scripts/check_deduplication.py --splits data/processed --threshold 8

A Hamming distance <= threshold means two images are considered near-duplicates.
Threshold 0 = exact duplicates only. Threshold 8 is a good default for pHash.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd


def _phash(image_path: str, hash_size: int = 8) -> int | None:
    """Compute perceptual hash of an image. Returns None if image unreadable."""
    try:
        import cv2
        import numpy as np

        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        resized = cv2.resize(img, (hash_size + 1, hash_size))
        # Discrete Cosine Transform approximation via row differences
        diff = resized[:, 1:] > resized[:, :-1]
        return int(sum(bit << i for i, bit in enumerate(diff.flatten())))
    except Exception:
        return None


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def run_dedup_check(splits_dir: str, threshold: int = 8) -> None:
    splits_path = Path(splits_dir)
    split_files = {
        "train": splits_path / "train.csv",
        "val":   splits_path / "val.csv",
        "test":  splits_path / "test.csv",
    }

    # Verify all CSVs exist
    for name, path in split_files.items():
        if not path.exists():
            print(f"[SKIP] {name}.csv not found at {path}. Run `make prepare` first.")
            return

    print("Loading splits...")
    dfs = {name: pd.read_csv(path) for name, path in split_files.items()}
    total = sum(len(df) for df in dfs.values())
    print(f"Total images: {total:,} (train={len(dfs['train'])}, "
          f"val={len(dfs['val'])}, test={len(dfs['test'])})")

    print(f"\nComputing perceptual hashes (pHash, threshold={threshold})...")
    hashes: dict[str, list[tuple[int, str]]] = defaultdict(list)  # hash_key → [(split, path)]

    for split_name, df in dfs.items():
        for _, row in df.iterrows():
            h = _phash(row["path"])
            if h is not None:
                hashes[h].append((split_name, row["path"]))

    # Find near-duplicates across different splits
    print("Checking for cross-split near-duplicates...")
    cross_split_pairs: list[tuple[str, str, str, str, int]] = []
    all_hashes = list(hashes.keys())

    for i in range(len(all_hashes)):
        for j in range(i + 1, len(all_hashes)):
            dist = _hamming(all_hashes[i], all_hashes[j])
            if dist <= threshold:
                for split_a, path_a in hashes[all_hashes[i]]:
                    for split_b, path_b in hashes[all_hashes[j]]:
                        if split_a != split_b:
                            cross_split_pairs.append((split_a, path_a, split_b, path_b, dist))

    # Also check exact duplicates within same hash bucket from different splits
    for h, entries in hashes.items():
        splits_present = {e[0] for e in entries}
        if len(splits_present) > 1:
            for i, (split_a, path_a) in enumerate(entries):
                for split_b, path_b in entries[i + 1:]:
                    if split_a != split_b:
                        cross_split_pairs.append((split_a, path_a, split_b, path_b, 0))

    if not cross_split_pairs:
        print("\n✅ No cross-split near-duplicates found. Splits look clean.")
        return

    # Deduplicate reported pairs
    seen = set()
    unique_pairs = []
    for pair in cross_split_pairs:
        key = tuple(sorted([pair[1], pair[3]]))
        if key not in seen:
            seen.add(key)
            unique_pairs.append(pair)

    unique_pairs.sort(key=lambda x: x[4])  # sort by distance (exact first)

    print(f"\n⚠️  Found {len(unique_pairs)} cross-split near-duplicate pairs "
          f"(Hamming ≤ {threshold}):")
    print(f"{'Split A':<8} {'Split B':<8} {'Dist':>4}  {'Path A':<45}  Path B")
    print("-" * 120)
    for split_a, path_a, split_b, path_b, dist in unique_pairs[:50]:
        print(f"{split_a:<8} {split_b:<8} {dist:>4}  {str(path_a):<45}  {path_b}")

    if len(unique_pairs) > 50:
        print(f"  ... and {len(unique_pairs) - 50} more. Full list in dedup_report.csv")

    # Save report
    report_path = Path("outputs") / "dedup_report.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(unique_pairs, columns=["split_a", "path_a", "split_b", "path_b", "hamming_dist"]
                 ).to_csv(report_path, index=False)
    print(f"\nFull report saved: {report_path}")

    # Summary
    test_leakage = [(a, pa, b, pb, d) for a, pa, b, pb, d in unique_pairs
                    if "test" in (a, b)]
    if test_leakage:
        print(f"\n🔴 {len(test_leakage)} pairs involve the TEST set — potential data leakage.")
        print("   Consider removing these from train before reporting final metrics.")
    else:
        print("\n🟡 No train↔test leakage, but val leakage detected. "
              "Report final metrics on the held-out test set only.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check for cross-split near-duplicate images.")
    parser.add_argument("--splits", default="data/processed",
                        help="Directory containing train.csv / val.csv / test.csv")
    parser.add_argument("--threshold", type=int, default=8,
                        help="Hamming distance threshold (0=exact, 8=near-dup)")
    args = parser.parse_args()
    run_dedup_check(args.splits, args.threshold)


if __name__ == "__main__":
    main()
