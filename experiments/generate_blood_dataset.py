
"""
Surgical Blood Lens Contamination Experiment

Physics-inspired simulation of blood droplets
and fluid films on an endoscopic lens.

Visual reference: SurgClean, CVPR 2026.

Features:
- Irregular blood geometry
- Variable optical thickness
- Light absorption
- Local optical scattering
- Local refraction
- Subtle wet reflections
- Digital interface preservation
- Resume interrupted generation
- Validate existing images
- Reconstruct complete metadata

Custom simulation, not an official SurgClean
implementation.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import shutil

import cv2
import numpy as np


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path("data/sisve")
TEST_CSV = ROOT / "splits/test.csv"
OUTPUT = ROOT / "processed/blood"

EXPECTED_IMAGES = 693
MIN_FREE_SPACE = 1024 ** 3

LEVELS = {
    "L1_mild": 0.70,
    "L2_moderate": 1.55,
    "L3_severe": 2.35,
}

EXPANSION = {
    0.70: 0.006,
    1.55: 0.022,
    2.35: 0.050,
}

INTERFACE_FRACTION = 0.05


# ==========================================
# 2. MULTISCALE FLUID TEXTURE
# ==========================================

def fluid_noise(h, w, rng):

    result = np.zeros(
        (h, w),
        dtype=np.float32
    )

    for scale, weight in [
        (4, 0.35),
        (8, 0.30),
        (16, 0.20),
        (32, 0.10),
        (64, 0.05),
    ]:

        noise = rng.random(
            (scale, scale)
        ).astype(np.float32)

        noise = cv2.resize(
            noise,
            (w, h),
            interpolation=cv2.INTER_CUBIC
        )

        result += weight * noise

    result -= result.min()
    result /= result.max() + 1e-8

    return result


# ==========================================
# 3. GENERATE IRREGULAR BLOOD FILM
# ==========================================

def generate_blood_film(h, w, rng):

    y, x = np.mgrid[0:h, 0:w]

    x = x.astype(np.float32)
    y = y.astype(np.float32)

    noise = fluid_noise(h, w, rng)

    film = np.zeros(
        (h, w),
        dtype=np.float32
    )

    size = min(h, w)

    # Select contamination location

    side = int(rng.integers(0, 4))

    if side == 0:

        cx = rng.uniform(0.05, 0.25) * w
        cy = rng.uniform(0.2, 0.8) * h

    elif side == 1:

        cx = rng.uniform(0.75, 0.95) * w
        cy = rng.uniform(0.2, 0.8) * h

    elif side == 2:

        cx = rng.uniform(0.2, 0.8) * w
        cy = rng.uniform(0.03, 0.25) * h

    else:

        cx = rng.uniform(0.2, 0.8) * w
        cy = rng.uniform(0.70, 0.90) * h

    # Generate connected irregular patches

    number = int(rng.integers(6, 12))

    for _ in range(number):

        px = cx + rng.normal(0, 0.10 * w)
        py = cy + rng.normal(0, 0.10 * h)

        rx = rng.uniform(0.035, 0.16) * size
        ry = rng.uniform(0.025, 0.13) * size

        angle = rng.uniform(0, np.pi)

        dx = x - px
        dy = y - py

        xr = (
            dx * np.cos(angle)
            + dy * np.sin(angle)
        )

        yr = (
            -dx * np.sin(angle)
            + dy * np.cos(angle)
        )

        theta = np.arctan2(
            yr / ry,
            xr / rx
        )

        boundary = (
            1.0
            + 0.15 * np.sin(
                3 * theta
                + rng.uniform(0, 6.28)
            )
            + 0.10 * np.sin(
                5 * theta
                + rng.uniform(0, 6.28)
            )
            + 0.06 * np.sin(
                9 * theta
                + rng.uniform(0, 6.28)
            )
        )

        radial = np.sqrt(
            (xr / rx) ** 2
            + (yr / ry) ** 2
        )

        radial /= boundary

        patch = np.exp(
            -1.8 * radial ** 4
        )

        patch *= rng.uniform(0.5, 1.0)

        film = np.maximum(
            film,
            patch.astype(np.float32)
        )

    # Smaller satellite droplets
    # Reduced to avoid artificial bubbles

    for _ in range(int(rng.integers(2, 6))):

        px = rng.uniform(0.05, 0.95) * w
        py = rng.uniform(0.05, 0.90) * h

        radius = rng.uniform(
            0.006, 0.022
        ) * size

        distance = (
            (x - px) ** 2
            + (y - py) ** 2
        ) / (radius ** 2)

        droplet = np.exp(
            -1.5 * distance ** 1.5
        )

        film = np.maximum(
            film,
            0.55 * droplet.astype(np.float32)
        )

    # Variable fluid thickness

    film *= 0.45 + 0.85 * noise

    # Soft optical boundaries

    film = cv2.GaussianBlur(
        film,
        (0, 0),
        sigmaX=max(1.5, size * 0.004)
    )

    film /= film.max() + 1e-8

    film[film < 0.025] = 0

    # Preserve surgical digital interface

    interface_start = int(
        h * (1 - INTERFACE_FRACTION)
    )

    film[interface_start:, :] = 0

    return film.astype(np.float32)


# ==========================================
# 4. BLOOD OPTICAL MODEL
# ==========================================

def apply_blood(image, film, strength):

    h, w = image.shape[:2]
    size = min(h, w)

    # --------------------------------------
    # A. ORGANIC SPATIAL EXPANSION
    # --------------------------------------

    expansion = EXPANSION[strength]

    radius = max(
        1,
        int(size * expansion)
    )

    kernel_size = 2 * radius + 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    expanded = cv2.dilate(
        film,
        kernel
    )

    if strength <= 0.70:

        blur_x = max(1.5, size * 0.004)
        blur_y = max(1.5, size * 0.003)
        mix = 0.55
        threshold = 0.020

    elif strength <= 1.55:

        blur_x = max(2.0, size * 0.008)
        blur_y = max(1.8, size * 0.006)
        mix = 0.68
        threshold = 0.018

    else:

        # Severe:
        # Softer, more transparent,
        # less bubble-like contamination

        blur_x = max(3.0, size * 0.014)
        blur_y = max(2.0, size * 0.009)
        mix = 0.78
        threshold = 0.014

    film = np.maximum(
        film,
        mix * expanded
    )

    film = cv2.GaussianBlur(
        film,
        (0, 0),
        sigmaX=blur_x,
        sigmaY=blur_y
    )

    film = np.clip(film, 0, 1)

    film[film < threshold] = 0

    interface_start = int(
        h * (1 - INTERFACE_FRACTION)
    )

    film[interface_start:, :] = 0

    thickness = (
        film * strength
    ).astype(np.float32)

    # Convert to approximate linear light

    original = (
        image.astype(np.float32) / 255.0
    )

    linear = original ** 2.2

    # --------------------------------------
    # B. REFRACTION
    # --------------------------------------

    grad_x = cv2.Sobel(
        thickness,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    grad_y = cv2.Sobel(
        thickness,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    yy, xx = np.mgrid[0:h, 0:w]

    displacement = size * 0.025

    map_x = (
        xx.astype(np.float32)
        - displacement * grad_x
    )

    map_y = (
        yy.astype(np.float32)
        - displacement * grad_y
    )

    refracted = cv2.remap(
        linear,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )

    # --------------------------------------
    # C. LOCAL OPTICAL DIFFUSION
    # --------------------------------------

    soft_scene = cv2.GaussianBlur(
        refracted,
        (0, 0),
        sigmaX=max(3, size * 0.025)
    )

    scatter = (
        1 - np.exp(-1.5 * thickness)
    )

    scatter = np.clip(
        scatter,
        0,
        0.95
    )

    optical_scene = (
        refracted * (1 - scatter[..., None])
        + soft_scene * scatter[..., None]
    )

    # --------------------------------------
    # D. BLOOD LIGHT ABSORPTION
    # --------------------------------------

    # OpenCV channel order: B, G, R

    absorption = np.array(
        [3.8, 3.1, 0.65],
        dtype=np.float32
    )

    transmission = np.exp(
        -thickness[..., None] * absorption
    )

    transmitted = (
        optical_scene * transmission
    )

    # --------------------------------------
    # E. DIFFUSE BLOOD CONTRIBUTION
    # --------------------------------------

    blood_color = np.array(
        [0.018, 0.008, 0.19],
        dtype=np.float32
    )

    ambient = (
        1 - np.exp(-thickness)
    )

    ambient *= 0.30

    result = (
        transmitted
        + ambient[..., None] * blood_color
    )

    # --------------------------------------
    # F. SUBTLE WET REFLECTION
    # --------------------------------------

    nx = -grad_x * 2.5
    ny = -grad_y * 2.5

    nz = np.ones_like(nx)

    norm = np.sqrt(
        nx ** 2
        + ny ** 2
        + nz ** 2
    ) + 1e-8

    nx /= norm
    ny /= norm
    nz /= norm

    reflection = np.clip(
        -0.35 * nx
        -0.45 * ny
        +0.82 * nz,
        0,
        1
    )

    reflection = reflection ** 24

    reflection *= ambient
    reflection *= 0.10

    result += reflection[..., None]

    # --------------------------------------
    # G. CONVERT BACK TO DISPLAY SPACE
    # --------------------------------------

    result = np.clip(
        result,
        0,
        1
    )

    result = result ** (1 / 2.2)

    result = np.round(
        result * 255
    ).astype(np.uint8)

    # Preserve unaffected pixels

    result[film == 0] = image[film == 0]

    # Preserve digital interface

    result[interface_start:, :] = (
        image[interface_start:, :]
    )

    # --------------------------------------
    # H. DEGRADATION STATISTICS
    # --------------------------------------

    opacity = 1 - np.mean(
        transmission,
        axis=2
    )

    opacity[interface_start:, :] = 0

    valid_opacity = opacity[
        :interface_start, :
    ]

    statistics = {

        "mean_attenuation": float(
            valid_opacity.mean()
        ),

        "max_attenuation": float(
            valid_opacity.max()
        ),

        "affected_fraction": float(
            np.mean(valid_opacity > 0.10)
        ),

        "strongly_affected_fraction": float(
            np.mean(valid_opacity > 0.50)
        ),

        "spatial_expansion": expansion,
    }

    return result, statistics


# ==========================================
# 5. VALIDATE EXISTING IMAGE
# ==========================================

def is_valid_image(path, expected_shape):

    if not path.is_file():
        return False

    if path.stat().st_size == 0:
        return False

    existing = cv2.imread(str(path))

    if existing is None:
        return False

    if existing.shape != expected_shape:
        return False

    return True


# ==========================================
# 6. SAFE IMAGE SAVING
# ==========================================

def save_image_safely(path, image):

    # Check storage before writing new image

    free_space = shutil.disk_usage(
        path.parent
    ).free

    if free_space < MIN_FREE_SPACE:

        raise RuntimeError(
            "Less than 1 GiB free storage. "
            "Free disk space before continuing."
        )

    # Temporary file prevents incomplete
    # output if computer shuts down

    temporary_path = path.with_name(
        path.stem + ".tmp.png"
    )

    if not cv2.imwrite(
        str(temporary_path),
        image
    ):

        raise RuntimeError(
            f"Cannot save: {temporary_path}"
        )

    temporary_path.replace(path)


# ==========================================
# 7. SAVE COMPARISON FIGURES
# ==========================================

def save_comparison(images, titles, path):

    panels = []

    for image, title in zip(images, titles):

        h, w = image.shape[:2]

        panel = np.full(
            (h + 45, w, 3),
            255,
            dtype=np.uint8
        )

        panel[45:, :, :] = image

        cv2.putText(
            panel,
            title,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )

        panels.append(panel)

    comparison = np.concatenate(
        panels,
        axis=1
    )

    save_image_safely(
        path,
        comparison
    )


# ==========================================
# 8. SAVE METADATA SAFELY
# ==========================================

def save_metadata(metadata, path):

    if not metadata:
        return

    temporary_path = path.with_suffix(
        ".tmp.csv"
    )

    with temporary_path.open(
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=metadata[0].keys()
        )

        writer.writeheader()
        writer.writerows(metadata)

    temporary_path.replace(path)


# ==========================================
# 9. MAIN EXPERIMENT
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=5
    )

    parser.add_argument(
        "--full",
        action="store_true"
    )

    args = parser.parse_args()

    # Load test split

    with TEST_CSV.open(newline="") as f:

        rows = list(csv.DictReader(f))

    assert len(rows) == EXPECTED_IMAGES, (
        f"Expected 693 images, found {len(rows)}"
    )

    # Select pilot or full experiment

    if args.full:

        output_root = OUTPUT

    else:

        if not 1 <= args.limit <= len(rows):

            raise ValueError("Invalid limit")

        rows = rows[:args.limit]

        output_root = (
            Path("results/blood/optical_pilot")
            / f"n{args.limit}"
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True
    )

    # Check duplicate filenames

    stems = [
        Path(row["image"]).stem
        for row in rows
    ]

    if len(stems) != len(set(stems)):

        raise RuntimeError(
            "Duplicate image filenames"
        )

    metadata = []

    skipped_count = 0
    generated_count = 0

    metadata_path = (
        output_root / "blood_metadata.csv"
    )

    print("=" * 55)
    print("OPTICAL BLOOD CONTAMINATION")
    print("RESUME MODE ENABLED")
    print("=" * 55)

    print(f"Original images: {len(rows)}")
    print(f"Expected outputs: {len(rows) * 3}")
    print(f"Output directory: {output_root}")

    # ======================================
    # 10. PROCESS IMAGES
    # ======================================

    for index, row in enumerate(
        rows,
        start=1
    ):

        image_path = Path(row["image"])

        image = cv2.imread(
            str(image_path)
        )

        if image is None:

            raise RuntimeError(
                f"Cannot read: {image_path}"
            )

        h, w = image.shape[:2]

        # Deterministic random seed

        digest = hashlib.sha256(
            image_path.stem.encode("utf-8")
        ).digest()

        seed = int.from_bytes(
            digest[:8],
            "big"
        )

        rng = np.random.default_rng(seed)

        # Same blood pattern for all levels

        film = generate_blood_film(
            h,
            w,
            rng
        )

        comparison_images = [image]
        comparison_titles = ["Original"]

        # ==================================
        # 11. GENERATE SEVERITY LEVELS
        # ==================================

        for level, strength in LEVELS.items():

            output_dir = output_root / level

            output_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            output_path = (
                output_dir
                / f"{image_path.stem}.png"
            )

            # Check existing image

            already_exists = (
                args.full
                and is_valid_image(
                    output_path,
                    image.shape
                )
            )

            # Calculate degradation statistics
            # even for previously generated
            # images to reconstruct metadata

            degraded, stats = apply_blood(
                image,
                film,
                strength
            )

            # ------------------------------
            # RESUME MECHANISM
            # ------------------------------

            if already_exists:

                skipped_count += 1

                print(
                    f"Skipped: "
                    f"{level}/{image_path.stem}",
                    flush=True
                )

            else:

                save_image_safely(
                    output_path,
                    degraded
                )

                generated_count += 1

                print(
                    f"Generated: "
                    f"{level}/{image_path.stem}",
                    flush=True
                )

            # ------------------------------
            # METADATA
            # ------------------------------

            metadata.append({

                "original": str(image_path),

                "mask": row["mask"],

                "case_id": row["case_id"],

                "level": level,

                "optical_strength": strength,

                "spatial_expansion":
                    stats["spatial_expansion"],

                "mean_attenuation":
                    stats["mean_attenuation"],

                "max_attenuation":
                    stats["max_attenuation"],

                "affected_fraction":
                    stats["affected_fraction"],

                "strongly_affected_fraction":
                    stats["strongly_affected_fraction"],

                "seed": seed,

                "output": str(output_path),

            })

            if not args.full:

                comparison_images.append(
                    degraded
                )

                affected_percent = (
                    stats["affected_fraction"]
                    * 100
                )

                comparison_titles.append(
                    f"{level} "
                    f"({affected_percent:.1f}%)"
                )

        # Pilot comparison figures

        if not args.full:

            comparison_dir = (
                output_root / "comparisons"
            )

            comparison_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            save_comparison(
                comparison_images,
                comparison_titles,
                comparison_dir
                / f"{image_path.stem}.png"
            )

        # Save metadata checkpoints
        # every 10 original images

        if (
            index % 10 == 0
            or index == len(rows)
        ):

            save_metadata(
                metadata,
                metadata_path
            )

        # Display progress

        print(
            f"Progress: {index}/{len(rows)} "
            f"| Skipped: {skipped_count} "
            f"| New: {generated_count}",
            flush=True
        )

    # ======================================
    # 12. SAVE FINAL METADATA
    # ======================================

    save_metadata(
        metadata,
        metadata_path
    )

    # ======================================
    # 13. FINAL VERIFICATION
    # ======================================

    print("\n" + "=" * 55)
    print("FINISHED!")
    print("=" * 55)

    print("Original images:", len(rows))
    print("Previously generated:", skipped_count)
    print("Newly generated:", generated_count)
    print("Total degraded images:", len(metadata))

    print("\nFinal image counts:")

    for level in LEVELS:

        level_dir = output_root / level

        count = sum(
            1 for stem in stems
            if (level_dir / f"{stem}.png").is_file()
        )

        print(f"{level}: {count}/{len(rows)}")

    print("\nSaved in:", output_root)
    print("Metadata:", metadata_path)

    print("=" * 55)


if __name__ == "__main__":
    main()
