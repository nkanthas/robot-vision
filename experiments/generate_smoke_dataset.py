
from pathlib import Path
import csv
import hashlib
import argparse

import cv2
import numpy as np


# ==========================================
# 1. Project configuration
# ==========================================

ROOT = Path("data/sisve")

TEST_CSV = ROOT / "splits/test.csv"

OUTPUT = ROOT / "processed/smoke"

LEVELS = {
    "L1_mild": 0.50,
    "L2_moderate": 0.85,
    "L3_severe": 1.20,
}

EXPECTED_IMAGES = 693

EXTENSIONS = {".png", ".jpg", ".jpeg"}


# ==========================================
# 2. Apply published smoke mask
# ==========================================

def apply_smoke(image, smoke_mask, strength):

    height, width = image.shape[:2]

    smoke_mask = cv2.resize(
        smoke_mask,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    # Normalize smoke mask to [0, 1]
    smoke_mask = smoke_mask.astype(np.float32) / 255.0

    # Control degradation severity
    alpha = np.clip(
        strength * smoke_mask,
        0, 1
    )

    # Published smoke compositing approach
    degraded = (
        image.astype(np.float32)
        * (1 - alpha[..., None])
        + 255.0 * alpha[..., None]
    )

    degraded = np.clip(
        degraded, 0, 255
    ).astype(np.uint8)

    return degraded, alpha


# ==========================================
# 3. Main experiment
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--masks",
        required=True,
        help="Directory containing published smoke masks"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of test images for pilot experiment"
    )

    args = parser.parse_args()

    mask_dir = Path(args.masks)

    if args.limit is None:
        output_root = OUTPUT
    else:
        output_root = Path(
            "results/smoke/pilot"
        ) / f"n{args.limit}"


    # ======================================
    # 4. Load original test split
    # ======================================

    with TEST_CSV.open(newline="") as f:
        test_rows = list(csv.DictReader(f))

    assert len(test_rows) == EXPECTED_IMAGES, (
        f"Expected {EXPECTED_IMAGES} test images, "
        f"found {len(test_rows)}"
    )

    if args.limit is not None:

        if args.limit < 1:
            raise ValueError("Limit must be positive")

        test_rows = test_rows[:args.limit]


    # ======================================
    # 5. Load published smoke mask paths
    # ======================================

    smoke_masks = sorted(
        p for p in mask_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    )

    if not smoke_masks:
        raise RuntimeError(
            f"No smoke masks found in {mask_dir}"
        )


    output_root.mkdir(
        parents=True,
        exist_ok=True
    )

    # Prevent accidental filename collisions
    stems = [
        Path(row["image"]).stem
        for row in test_rows
    ]

    if len(stems) != len(set(stems)):
        raise RuntimeError(
            "Duplicate image filenames detected"
        )


    print("=" * 55)
    print("SURGICAL SMOKE DATASET GENERATION")
    print("=" * 55)

    print(f"Test images: {len(test_rows)}")
    print(f"Available smoke masks: {len(smoke_masks)}")
    print(f"Severity levels: {len(LEVELS)}")
    print(f"Expected outputs: {len(test_rows) * 3}")
    print(f"Output directory: {output_root}")

    print("=" * 55)

    metadata = []


    # ======================================
    # 6. Process all test images
    # ======================================

    for index, row in enumerate(
        test_rows,
        start=1
    ):

        image_path = Path(row["image"])

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Cannot read: {image_path}"
            )


        # ----------------------------------
        # Deterministic smoke mask selection
        # ----------------------------------

        digest = hashlib.sha256(
            image_path.stem.encode("utf-8")
        ).digest()

        mask_index = (
            int.from_bytes(digest[:8], "big")
            % len(smoke_masks)
        )

        smoke_mask_path = smoke_masks[mask_index]

        smoke_mask = cv2.imread(
            str(smoke_mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if smoke_mask is None:
            raise RuntimeError(
                f"Cannot read: {smoke_mask_path}"
            )


        # ----------------------------------
        # Generate three severity levels
        # ----------------------------------

        for level, strength in LEVELS.items():

            degraded, alpha = apply_smoke(
                image,
                smoke_mask,
                strength
            )


            # Save degraded surgical image

            output_dir = output_root / level

            output_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            output_path = (
                output_dir
                / f"{image_path.stem}.png"
            )

            if not cv2.imwrite(
                str(output_path),
                degraded
            ):
                raise RuntimeError(
                    f"Cannot save: {output_path}"
                )


           


            # Record experimental metadata

            metadata.append({

                "original": str(image_path),

                "mask": row["mask"],

                "case_id": row["case_id"],

                "smoke_mask": str(smoke_mask_path),

                "level": level,

                "strength": strength,

                "mean_opacity": float(alpha.mean()),

                "max_opacity": float(alpha.max()),

                "output": str(output_path),

            })


        if index % 50 == 0 or index == len(test_rows):

            print(
                f"Processed {index}/{len(test_rows)} images"
            )


    # ======================================
    # 7. Save experimental metadata
    # ======================================

    metadata_path = (
        output_root / "smoke_metadata.csv"
    )

    with metadata_path.open(
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=metadata[0].keys()
        )

        writer.writeheader()
        writer.writerows(metadata)


    # ======================================
    # 8. Final summary
    # ======================================

    print("\n" + "=" * 55)

    print("FINISHED!")

    print("Original test images:", len(test_rows))

    print("Smoke-degraded copies:", len(metadata))

    print("Saved in:", output_root)

    print("Metadata:", metadata_path)

    print("=" * 55)


if __name__ == "__main__":
    main()
