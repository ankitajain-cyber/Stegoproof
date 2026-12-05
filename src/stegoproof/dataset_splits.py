"""Leakage-free ALASKA2 subset manifest and Train/Calibration/Validation/Test splitter."""

import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

ALASKA2_CLASSES = ("Cover", "JMiPOD", "JUNIWARD", "UERD")
DEFAULT_SPLIT_RATIOS = {
    "train": 0.60,
    "calibration": 0.15,
    "validation": 0.10,
    "test": 0.15,
}


def discover_alaska2_ids(
    dataset_root: Union[str, Path],
    classes: Tuple[str, ...] = ALASKA2_CLASSES,
    max_ids: Optional[int] = None,
    seed: int = 42,
) -> List[str]:
    """Find base filenames present across ALASKA2 class folders (Cover + stego algorithms)."""
    root = Path(dataset_root)
    cover_dir = root / "Cover"
    if not cover_dir.is_dir():
        raise FileNotFoundError(f"Expected 'Cover' directory inside {root}")

    stego_dirs = [root / cls_name for cls_name in classes if cls_name != "Cover" and (root / cls_name).is_dir()]
    if not stego_dirs:
        raise FileNotFoundError(
            f"No stego algorithm subdirectories found in {root}. Expected at least one of {classes[1:]}."
        )

    cover_files = sorted(
        p.name for p in cover_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    # Keep only IDs that exist in Cover and at least one stego folder
    valid_ids = [
        fname
        for fname in cover_files
        if any((sdir / fname).is_file() for sdir in stego_dirs)
    ]

    rng = random.Random(seed)
    rng.shuffle(valid_ids)

    if max_ids is not None and max_ids > 0:
        valid_ids = valid_ids[:max_ids]

    return sorted(valid_ids)


def build_alaska2_splits(
    dataset_root: Union[str, Path],
    output_dir: Union[str, Path],
    ratios: Dict[str, float] = DEFAULT_SPLIT_RATIOS,
    max_ids: Optional[int] = None,
    seed: int = 42,
    classes: Tuple[str, ...] = ALASKA2_CLASSES,
) -> Dict[str, Any]:
    """Partition base image IDs into strictly disjoint train/calibration/validation/test CSVs."""
    total_ratio = sum(ratios.values())
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}")

    root = Path(dataset_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_ids = discover_alaska2_ids(root, classes=classes, max_ids=max_ids, seed=seed)
    n_total = len(image_ids)
    if n_total < 4:
        raise ValueError(f"Need at least 4 unique base image IDs to form 4 splits, found {n_total}.")

    rng = random.Random(seed)
    shuffled_ids = list(image_ids)
    rng.shuffle(shuffled_ids)

    n_train = max(1, int(round(n_total * ratios["train"])))
    n_cal = max(1, int(round(n_total * ratios["calibration"])))
    n_val = max(1, int(round(n_total * ratios["validation"])))
    n_test = n_total - (n_train + n_cal + n_val)
    if n_test < 1:
        # Adjust from train if dataset is very small
        n_train = max(1, n_train - (1 - n_test))
        n_test = n_total - (n_train + n_cal + n_val)

    split_id_map = {
        "train": sorted(shuffled_ids[:n_train]),
        "calibration": sorted(shuffled_ids[n_train : n_train + n_cal]),
        "validation": sorted(shuffled_ids[n_train + n_cal : n_train + n_cal + n_val]),
        "test": sorted(shuffled_ids[n_train + n_cal + n_val :]),
    }

    # Strict zero-leakage check across all split pairs
    seen_ids = set()
    for split_name, id_list in split_id_map.items():
        overlap = seen_ids.intersection(id_list)
        if overlap:
            raise RuntimeError(f"Data leakage detected in split '{split_name}': {overlap}")
        seen_ids.update(id_list)

    available_classes = [c for c in classes if (root / c).is_dir()]
    split_counts: Dict[str, Dict[str, int]] = {}

    for split_name, id_list in split_id_map.items():
        csv_path = out_dir / f"{split_name}.csv"
        rows_written = 0
        cover_count = 0
        stego_count = 0

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["image_id", "split", "algorithm", "label", "rel_path"],
            )
            writer.writeheader()
            for img_id in id_list:
                for cls_name in available_classes:
                    candidate = root / cls_name / img_id
                    if candidate.is_file():
                        is_stego = 0 if cls_name == "Cover" else 1
                        writer.writerow(
                            {
                                "image_id": img_id,
                                "split": split_name,
                                "algorithm": cls_name,
                                "label": is_stego,
                                "rel_path": f"{cls_name}/{img_id}",
                            }
                        )
                        rows_written += 1
                        if is_stego == 0:
                            cover_count += 1
                        else:
                            stego_count += 1

        split_counts[split_name] = {
            "unique_image_ids": len(id_list),
            "total_samples": rows_written,
            "cover_samples": cover_count,
            "stego_samples": stego_count,
        }

    summary = {
        "dataset_root": str(root.resolve()),
        "seed": seed,
        "ratios": ratios,
        "classes": available_classes,
        "total_unique_image_ids": n_total,
        "zero_leakage_verified": True,
        "splits": split_counts,
    }
    summary_path = out_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
