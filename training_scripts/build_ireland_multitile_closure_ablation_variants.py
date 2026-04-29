from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "processed" / "ireland_multitile_u_joint_e32n34"

SOURCE_VARIANTS = {
    "joint_6ch_time_mask": "joint_5ch_no_time_mask",
    "target_6ch_time_mask": "target_5ch_no_time_mask",
}

SOURCE_CHANNELS = ["disp", "velocity", "acceleration", "day_sin", "day_cos", "time_mask"]
TARGET_CHANNELS = ["disp", "velocity", "acceleration", "day_sin", "day_cos"]


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _build_variant(source_variant: str, target_variant: str) -> None:
    source_dir = DATASET_ROOT / source_variant
    target_dir = DATASET_ROOT / target_variant
    target_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        source_x = np.load(source_dir / f"X_{split}.npy", mmap_mode="r")
        target_x = source_x[:, :, :5, :, :].astype(np.float32)
        np.save(target_dir / f"X_{split}.npy", target_x)

        for suffix in (f"Y_{split}.npy", f"origins_{split}.npy", f"meta_{split}.npz"):
            src_path = source_dir / suffix
            if src_path.exists():
                _link_or_copy(src_path, target_dir / suffix)


def main() -> None:
    metadata_dir = DATASET_ROOT / "metadata"
    channels_path = metadata_dir / "channels.json"
    channels_json = json.loads(channels_path.read_text(encoding="utf-8"))
    channels_json["joint_5ch_no_time_mask"] = TARGET_CHANNELS
    channels_json["target_5ch_no_time_mask"] = TARGET_CHANNELS
    channels_json["source_reference_no_time_mask"] = {
        "source_channels": SOURCE_CHANNELS,
        "target_channels": TARGET_CHANNELS,
    }
    channels_path.write_text(json.dumps(channels_json, ensure_ascii=False, indent=2), encoding="utf-8")

    ablation_meta = {
        "description": "Closure ablation variants derived from the 6-channel Ireland-wide dataset by removing time_mask.",
        "variants": SOURCE_VARIANTS,
    }
    (metadata_dir / "closure_ablation_variants.json").write_text(
        json.dumps(ablation_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for source_variant, target_variant in SOURCE_VARIANTS.items():
        _build_variant(source_variant, target_variant)

    print(
        json.dumps(
            {
                "dataset_root": str(DATASET_ROOT),
                "created_variants": list(SOURCE_VARIANTS.values()),
                "target_channels": TARGET_CHANNELS,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
