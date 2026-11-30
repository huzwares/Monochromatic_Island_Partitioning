from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

GEOMETRIES: tuple[str, ...] = (
    "uniform",
    "alternating_grid",
    "circles",
    "moons",
    "spirals",
    "sine",
    "parabola",
    "pinwheel",
    "box_in_box",
    "xor_grid",
    "bullseye",
    "diamond_in_diamond",
    "multi_arm_spirals",
    "s_curve",
    "sinusoidal_bands",
    "radial_sectors",
    "ring_of_blobs",
)

LABEL_RED = 1
LABEL_BLUE = 0
COORD_MIN = 1
COORD_MAX = 500


def _empty_points() -> np.ndarray:
    """Return a correctly shaped empty 2-D point array."""
    return np.empty((0, 2), dtype=float)


def _sample_disk_or_annulus(
    n: int,
    radius_min: float,
    radius_max: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample uniformly by area from a disk/annulus centered at the origin."""
    if n == 0:
        return _empty_points()
    if radius_min < 0 or radius_max <= radius_min:
        raise ValueError("Require 0 <= radius_min < radius_max.")
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    radius = np.sqrt(radius_min**2 + rng.random(n) * (radius_max**2 - radius_min**2))
    return np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))


def _sample_union_of_annuli(
    n: int,
    annuli: list[tuple[float, float]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample uniformly by area from a union of non-overlapping annuli."""
    if n == 0:
        return _empty_points()
    if not annuli or any(r0 < 0 or r1 <= r0 for r0, r1 in annuli):
        raise ValueError("Annuli must contain valid (inner, outer) radii.")

    weights = np.asarray([r1**2 - r0**2 for r0, r1 in annuli], dtype=float)
    probabilities = weights / weights.sum()
    assignments = rng.choice(len(annuli), size=n, p=probabilities)
    points = np.empty((n, 2), dtype=float)
    for annulus_index, (r0, r1) in enumerate(annuli):
        selected = np.flatnonzero(assignments == annulus_index)
        points[selected] = _sample_disk_or_annulus(len(selected), r0, r1, rng)
    return points


def _sample_diamond_region(
    n: int,
    radius_min: float,
    radius_max: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if n == 0:
        return _empty_points()
    if radius_min < 0 or radius_max <= radius_min:
        raise ValueError("Require 0 <= radius_min < radius_max.")

    accepted: list[np.ndarray] = []
    n_accepted = 0
    while n_accepted < n:
        remaining = n - n_accepted
        candidates = rng.uniform(
            -radius_max, radius_max, size=(max(64, 3 * remaining), 2)
        )
        l1_radius = np.abs(candidates).sum(axis=1)
        mask = (l1_radius > radius_min) & (l1_radius <= radius_max)
        valid = candidates[mask]
        if len(valid):
            accepted.append(valid)
            n_accepted += len(valid)
    return np.vstack(accepted)[:n]


def _sample_outside_inner_square(
    n: int,
    outer_half_width: float,
    inner_half_width: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if n == 0:
        return _empty_points()
    if not 0 <= inner_half_width < outer_half_width:
        raise ValueError("Require 0 <= inner_half_width < outer_half_width.")

    accepted: list[np.ndarray] = []
    n_accepted = 0
    while n_accepted < n:
        remaining = n - n_accepted
        candidates = rng.uniform(
            -outer_half_width,
            outer_half_width,
            size=(max(64, 2 * remaining), 2),
        )
        outside_inner = np.max(np.abs(candidates), axis=1) > inner_half_width
        valid = candidates[outside_inner]
        if len(valid):
            accepted.append(valid)
            n_accepted += len(valid)
    return np.vstack(accepted)[:n]


def _sample_checkerboard(
    n_red: int,
    n_blue: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample alternating colors from a jittered checkerboard lattice."""
    max_per_class = max(n_red, n_blue)
    grid_size = max(4, math.ceil(math.sqrt(2 * max_per_class)))
    gx, gy = np.meshgrid(np.arange(grid_size), np.arange(grid_size), indexing="xy")
    parity = (gx + gy) % 2
    cell_size = 10.0 / grid_size
    cell_centers = np.column_stack(
        (
            -5.0 + (gx.ravel() + 0.5) * cell_size,
            -5.0 + (gy.ravel() + 0.5) * cell_size,
        )
    )
    red_slots = cell_centers[parity.ravel() == 0]
    blue_slots = cell_centers[parity.ravel() == 1]

    if len(red_slots) < n_red or len(blue_slots) < n_blue:
        raise RuntimeError("Internal error: checkerboard grid has too few slots.")

    red = red_slots[rng.choice(len(red_slots), size=n_red, replace=False)].copy()
    blue = blue_slots[rng.choice(len(blue_slots), size=n_blue, replace=False)].copy()
    if n_red:
        red += rng.uniform(-0.20 * cell_size, 0.20 * cell_size, size=red.shape)
    if n_blue:
        blue += rng.uniform(-0.20 * cell_size, 0.20 * cell_size, size=blue.shape)
    return red, blue


def _sample_geometry(
    geometry: str,
    n_red: int,
    n_blue: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if geometry == "uniform":
        red = rng.uniform(-4.5, 4.5, size=(n_red, 2))
        blue = rng.uniform(-4.5, 4.5, size=(n_blue, 2))

    elif geometry == "alternating_grid":
        return _sample_checkerboard(n_red, n_blue, rng)

    elif geometry == "circles":
        red = _sample_disk_or_annulus(n_red, 0.0, 1.45, rng)
        blue = _sample_disk_or_annulus(n_blue, 2.45, 4.35, rng)

    elif geometry == "moons":
        theta_red = rng.uniform(0.0, np.pi, size=n_red)
        theta_blue = rng.uniform(0.0, np.pi, size=n_blue)
        red = np.column_stack((np.cos(theta_red), np.sin(theta_red)))
        blue = np.column_stack((1.0 - np.cos(theta_blue), 0.5 - np.sin(theta_blue)))
        if n_red:
            red += rng.normal(0.0, 0.035, size=red.shape)
        if n_blue:
            blue += rng.normal(0.0, 0.035, size=blue.shape)

    elif geometry == "spirals":
        t_red = rng.uniform(0.0, 4.0 * np.pi, size=n_red)
        t_blue = rng.uniform(0.0, 4.0 * np.pi, size=n_blue)
        r_red = 0.35 + 0.30 * t_red
        r_blue = 0.35 + 0.30 * t_blue
        red = np.column_stack((r_red * np.cos(t_red), r_red * np.sin(t_red)))
        blue = np.column_stack((-r_blue * np.cos(t_blue), -r_blue * np.sin(t_blue)))
        if n_red:
            red += rng.normal(0.0, 0.045, size=red.shape)
        if n_blue:
            blue += rng.normal(0.0, 0.045, size=blue.shape)

    elif geometry == "sine":
        x_red = rng.uniform(-5.0, 5.0, size=n_red)
        x_blue = rng.uniform(-5.0, 5.0, size=n_blue)
        red_offset = rng.uniform(0.55, 1.55, size=n_red)
        blue_offset = rng.uniform(0.55, 1.55, size=n_blue)
        red = np.column_stack((x_red, np.sin(1.2 * x_red) + red_offset))
        blue = np.column_stack((x_blue, np.sin(1.2 * x_blue) - blue_offset))

    elif geometry == "parabola":
        x_red = rng.uniform(-3.3, 3.3, size=n_red)
        x_blue = rng.uniform(-3.3, 3.3, size=n_blue)
        boundary_red = 0.28 * x_red**2
        boundary_blue = 0.28 * x_blue**2
        red = np.column_stack(
            (x_red, boundary_red + rng.uniform(0.55, 1.70, size=n_red))
        )
        blue = np.column_stack(
            (x_blue, boundary_blue - rng.uniform(0.55, 1.70, size=n_blue))
        )

    elif geometry == "pinwheel":
        red_arm = rng.choice(np.array([0.0, np.pi]), size=n_red)
        blue_arm = rng.choice(np.array([np.pi / 2.0, 3.0 * np.pi / 2.0]), size=n_blue)
        r_red = np.sqrt(0.45**2 + rng.random(n_red) * (4.25**2 - 0.45**2))
        r_blue = np.sqrt(0.45**2 + rng.random(n_blue) * (4.25**2 - 0.45**2))
        theta_red = red_arm + rng.uniform(0.0, np.pi / 2.0, size=n_red) + 0.32 * r_red
        theta_blue = (
            blue_arm + rng.uniform(0.0, np.pi / 2.0, size=n_blue) + 0.32 * r_blue
        )
        red = np.column_stack((r_red * np.cos(theta_red), r_red * np.sin(theta_red)))
        blue = np.column_stack(
            (r_blue * np.cos(theta_blue), r_blue * np.sin(theta_blue))
        )

    elif geometry == "box_in_box":
        red = rng.uniform(-1.45, 1.45, size=(n_red, 2))
        blue = _sample_outside_inner_square(
            n_blue, outer_half_width=4.45, inner_half_width=2.35, rng=rng
        )

    elif geometry == "xor_grid":
        red_centers = np.array([[-2.0, -2.0], [2.0, 2.0]])
        blue_centers = np.array([[-2.0, 2.0], [2.0, -2.0]])
        red_centers_for_points = red_centers[rng.integers(0, 2, size=n_red)]
        blue_centers_for_points = blue_centers[rng.integers(0, 2, size=n_blue)]
        red = red_centers_for_points + rng.normal(0.0, 0.38, size=(n_red, 2))
        blue = blue_centers_for_points + rng.normal(0.0, 0.38, size=(n_blue, 2))

    elif geometry == "bullseye":
        red = _sample_union_of_annuli(n_red, [(0.0, 1.0), (2.0, 3.0)], rng)
        blue = _sample_union_of_annuli(n_blue, [(1.0, 2.0), (3.0, 4.0)], rng)

    elif geometry == "diamond_in_diamond":
        red = _sample_diamond_region(n_red, 0.0, 1.65, rng)
        blue = _sample_diamond_region(n_blue, 2.45, 4.4, rng)

    elif geometry == "multi_arm_spirals":
        arm_angles = np.arange(4, dtype=float) * (np.pi / 2.0)
        red_arm = rng.choice(np.array([0, 2]), size=n_red)
        blue_arm = rng.choice(np.array([1, 3]), size=n_blue)
        r_red = rng.uniform(0.35, 4.2, size=n_red)
        r_blue = rng.uniform(0.35, 4.2, size=n_blue)
        theta_red = (
            arm_angles[red_arm] + 1.05 * r_red + rng.normal(0.0, 0.035, size=n_red)
        )
        theta_blue = (
            arm_angles[blue_arm] + 1.05 * r_blue + rng.normal(0.0, 0.035, size=n_blue)
        )
        red = np.column_stack((r_red * np.cos(theta_red), r_red * np.sin(theta_red)))
        blue = np.column_stack(
            (r_blue * np.cos(theta_blue), r_blue * np.sin(theta_blue))
        )

    elif geometry == "s_curve":
        x_red = rng.uniform(-3.3, 3.3, size=n_red)
        x_blue = rng.uniform(-3.3, 3.3, size=n_blue)
        boundary_red = 0.11 * x_red**3 - 0.75 * x_red
        boundary_blue = 0.11 * x_blue**3 - 0.75 * x_blue
        red = np.column_stack(
            (x_red, boundary_red + rng.uniform(0.45, 1.45, size=n_red))
        )
        blue = np.column_stack(
            (x_blue, boundary_blue - rng.uniform(0.45, 1.45, size=n_blue))
        )

    elif geometry == "sinusoidal_bands":
        offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        red_offsets = offsets[np.array([0, 2, 4])]
        blue_offsets = offsets[np.array([1, 3])]
        x_red = rng.uniform(-5.0, 5.0, size=n_red)
        x_blue = rng.uniform(-5.0, 5.0, size=n_blue)
        selected_red_offsets = rng.choice(red_offsets, size=n_red)
        selected_blue_offsets = rng.choice(blue_offsets, size=n_blue)
        red = np.column_stack(
            (
                x_red,
                0.75 * np.sin(1.15 * x_red)
                + selected_red_offsets
                + rng.uniform(-0.16, 0.16, n_red),
            )
        )
        blue = np.column_stack(
            (
                x_blue,
                0.75 * np.sin(1.15 * x_blue)
                + selected_blue_offsets
                + rng.uniform(-0.16, 0.16, n_blue),
            )
        )

    elif geometry == "radial_sectors":
        sector_count = 8
        sector_width = 2.0 * np.pi / sector_count
        red_sector = rng.choice(np.array([0, 2, 4, 6]), size=n_red)
        blue_sector = rng.choice(np.array([1, 3, 5, 7]), size=n_blue)
        theta_red = (red_sector + rng.random(n_red)) * sector_width
        theta_blue = (blue_sector + rng.random(n_blue)) * sector_width
        r_red = np.sqrt(0.65**2 + rng.random(n_red) * (4.3**2 - 0.65**2))
        r_blue = np.sqrt(0.65**2 + rng.random(n_blue) * (4.3**2 - 0.65**2))
        red = np.column_stack((r_red * np.cos(theta_red), r_red * np.sin(theta_red)))
        blue = np.column_stack(
            (r_blue * np.cos(theta_blue), r_blue * np.sin(theta_blue))
        )

    elif geometry == "ring_of_blobs":
        centers_angles = np.arange(8, dtype=float) * (2.0 * np.pi / 8.0)
        centers = np.column_stack(
            (3.0 * np.cos(centers_angles), 3.0 * np.sin(centers_angles))
        )
        red_centers = centers[np.array([0, 2, 4, 6])]
        blue_centers = centers[np.array([1, 3, 5, 7])]
        red = red_centers[rng.integers(0, len(red_centers), size=n_red)]
        blue = blue_centers[rng.integers(0, len(blue_centers), size=n_blue)]
        red = red + rng.normal(0.0, 0.24, size=red.shape)
        blue = blue + rng.normal(0.0, 0.24, size=blue.shape)

    else:
        raise ValueError(f"Unknown geometry: {geometry!r}")

    return red, blue


def _normalize_coordinates(points: np.ndarray) -> np.ndarray:
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("points must be a non-empty array with shape (n, 2).")
    if not np.isfinite(points).all():
        raise ValueError("Generated coordinates contain NaN or infinity.")

    minima = points.min(axis=0)
    spans = np.ptp(points, axis=0)
    max_span = float(spans.max())
    if max_span <= np.finfo(float).eps:
        raise ValueError("Cannot normalize a point cloud with zero coordinate span.")

    available_span = float(COORD_MAX - COORD_MIN)
    scale = available_span / max_span
    scaled = (points - minima) * scale

    scaled_spans = spans * scale
    margins = (available_span - scaled_spans) / 2.0
    centered = scaled + margins

    normalized = np.rint(centered).astype(np.int32) + COORD_MIN
    if normalized.min() < COORD_MIN or normalized.max() > COORD_MAX:
        raise RuntimeError(
            "Internal error: normalization produced out-of-range coordinates."
        )

    bbox_min = normalized.min(axis=0)
    bbox_max = normalized.max(axis=0)
    expected_center = (COORD_MIN + COORD_MAX) / 2.0
    actual_center = (bbox_min + bbox_max) / 2.0
    if np.any(np.abs(actual_center - expected_center) > 1.0):
        raise RuntimeError("Internal error: normalized point cloud is not centered.")
    return normalized


def _make_class_counts(
    points_per_dataset: int,
    balanced: bool,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Return (red_count, blue_count), keeping both classes non-empty."""
    n_points = points_per_dataset
    if balanced:
        n_red = n_points // 2
        n_blue = n_points - n_red
        return n_red, n_blue

    minority_min = max(2, math.ceil(0.20 * n_points))
    minority_max = min(n_points // 2, math.floor(0.36 * n_points))
    if minority_max < minority_min:
        minority_min = minority_max = max(1, n_points // 2)
    minority_count = int(rng.integers(minority_min, minority_max + 1))
    if rng.random() < 0.5:
        return minority_count, n_points - minority_count
    return n_points - minority_count, minority_count


def generate_datasets(
    filename: str | Path,
    points_per_dataset: int = 40,
    seed: int = 42,
    datasets_per_geometry: int = 10,
    noise_level: float = 0.0,
) -> np.ndarray:
    if not isinstance(points_per_dataset, (int, np.integer)) or points_per_dataset < 10:
        raise ValueError("points_per_dataset must be an integer >= 10.")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if (
        not isinstance(datasets_per_geometry, (int, np.integer))
        or datasets_per_geometry < 1
    ):
        raise ValueError("datasets_per_geometry must be an integer >= 1.")
    if not np.isfinite(noise_level) or noise_level < 0 or noise_level > 0.5:
        raise ValueError("noise_level must be between 0.0 and 0.5 inclusive.")

    output_path = Path(filename)
    if output_path.suffix.lower() == ".npy":
        output_path = output_path.with_suffix(".npy")
    else:
        output_path = Path(f"{output_path}.npy")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_datasets = len(GEOMETRIES) * int(datasets_per_geometry)
    datasets = np.empty(
        (total_datasets, points_per_dataset, 3),
        dtype=np.int32,
    )
    master_sequence = np.random.SeedSequence(int(seed))
    child_sequences = master_sequence.spawn(total_datasets)
    metadata_datasets: list[dict[str, object]] = []
    dataset_index = 0
    for geometry in GEOMETRIES:
        for replicate in range(int(datasets_per_geometry)):
            child_seed = int(
                child_sequences[dataset_index].generate_state(1, dtype=np.uint64)[0]
            )
            rng = np.random.default_rng(child_seed)
            balanced = replicate % 2 == 0
            n_red, n_blue = _make_class_counts(points_per_dataset, balanced, rng)
            red, blue = _sample_geometry(geometry, n_red, n_blue, rng)
            if noise_level > 0:
                if len(red):
                    red = red + rng.normal(0.0, noise_level, size=red.shape)
                if len(blue):
                    blue = blue + rng.normal(0.0, noise_level, size=blue.shape)

            points_xy = np.vstack((red, blue))
            labels = np.concatenate(
                (
                    np.full(len(red), LABEL_RED, dtype=np.int32),
                    np.full(len(blue), LABEL_BLUE, dtype=np.int32),
                )
            )
            if (
                len(points_xy) != points_per_dataset
                or len(labels) != points_per_dataset
            ):
                raise RuntimeError(
                    "Internal error: generated point count is incorrect."
                )

            normalized_xy = _normalize_coordinates(points_xy)
            shuffle = rng.permutation(points_per_dataset)
            normalized_xy = normalized_xy[shuffle]
            labels = labels[shuffle]

            datasets[dataset_index, :, 0:2] = normalized_xy
            datasets[dataset_index, :, 2] = labels
            metadata_datasets.append(
                {
                    "dataset_index": dataset_index,
                    "geometry": geometry,
                    "replicate": replicate,
                    "balance": "balanced" if balanced else "imbalanced",
                    "red_count": n_red,
                    "blue_count": n_blue,
                    "dataset_seed": child_seed,
                    "normalization": "isotropic_fit_bbox_centered",
                }
            )
            dataset_index += 1

    if datasets.shape != (total_datasets, points_per_dataset, 3):
        raise RuntimeError("Internal error: unexpected output array shape.")
    if not np.isin(datasets[:, :, 2], [LABEL_BLUE, LABEL_RED]).all():
        raise RuntimeError("Internal error: unexpected class label found.")
    if datasets[:, :, :2].min() < COORD_MIN or datasets[:, :, :2].max() > COORD_MAX:
        raise RuntimeError(
            "Internal error: coordinates fell outside configured bounds."
        )

    np.save(output_path, datasets)
    metadata_path = output_path.with_name(f"{output_path.stem}_metadata.json")
    metadata = {
        "generator": Path(__file__).name,
        "seed": int(seed),
        "points_per_dataset": int(points_per_dataset),
        "datasets_per_geometry": int(datasets_per_geometry),
        "geometry_count": len(GEOMETRIES),
        "total_datasets": total_datasets,
        "noise_level": float(noise_level),
        "normalization": {
            "method": "isotropic_fit_bbox_centered",
            "coordinate_min": COORD_MIN,
            "coordinate_max": COORD_MAX,
            "preserves_aspect_ratio": True,
            "centers_bounding_box": True,
        },
        "coordinate_min": COORD_MIN,
        "coordinate_max": COORD_MAX,
        "label_mapping": {"blue": LABEL_BLUE, "red": LABEL_RED},
        "geometries": list(GEOMETRIES),
        "datasets": metadata_datasets,
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print(f"Generated {total_datasets} datasets across {len(GEOMETRIES)} geometries.")
    print(
        f"Each geometry has {datasets_per_geometry} datasets; class balance "
        "alternates between balanced and imbalanced (starting balanced)."
    )
    print(
        f"Saved array to: {output_path} (shape={datasets.shape}, dtype={datasets.dtype})"
    )
    print(f"Saved metadata to: {metadata_path}")
    return datasets


def plot_datasets(
    filename: str | Path,
    output_filename: str | Path | None = None,
    plots_per_row: int = 10,
) -> Path | None:
    """Plot datasets in rows of ``plots_per_row`` panels and save a PNG."""
    if not isinstance(plots_per_row, (int, np.integer)) or plots_per_row < 1:
        raise ValueError("plots_per_row must be an integer >= 1.")
    input_path = Path(filename)
    if input_path.suffix.lower() != ".npy" and not input_path.exists():
        input_path = Path(f"{input_path}.npy")
    try:
        datasets = np.load(input_path)
    except FileNotFoundError:
        print(f"Error: could not find dataset file {input_path!s}")
        return None

    if datasets.ndim != 3 or datasets.shape[2] != 3:
        raise ValueError("Expected array shape (num_datasets, points_per_dataset, 3).")
    if datasets.shape[0] == 0:
        raise ValueError("Cannot plot an empty dataset collection.")

    metadata_path = input_path.with_name(f"{input_path.stem}_metadata.json")
    per_dataset_metadata: list[dict[str, object]] = []
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as file:
            loaded_metadata = json.load(file)
        per_dataset_metadata = loaded_metadata.get("datasets", [])

    if output_filename is None:
        output_path = input_path.with_name(f"{input_path.stem}_plot.png")
    else:
        output_path = Path(output_filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    num_datasets = datasets.shape[0]
    num_cols = int(plots_per_row)
    num_rows = math.ceil(num_datasets / num_cols)
    panel_size_inches = 2.05
    fig, axes = plt.subplots(
        num_rows,
        num_cols,
        figsize=(
            num_cols * panel_size_inches,
            num_rows * panel_size_inches,
        ),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    red_color = "#ff9595"
    blue_color = "#a4c9d9"
    edge_color = "#202020"

    for index, ax in enumerate(axes_flat):
        if index >= num_datasets:
            ax.axis("off")
            continue

        data = datasets[index]
        labels = data[:, 2]
        red_mask = labels == LABEL_RED
        blue_mask = labels == LABEL_BLUE
        ax.scatter(
            data[red_mask, 0],
            data[red_mask, 1],
            c=red_color,
            s=12,
            edgecolors=edge_color,
            linewidths=0.35,
        )
        ax.scatter(
            data[blue_mask, 0],
            data[blue_mask, 1],
            c=blue_color,
            s=12,
            edgecolors=edge_color,
            linewidths=0.35,
        )
        ax.set_xlim(COORD_MIN - 5, COORD_MAX + 5)
        ax.set_ylim(COORD_MIN - 5, COORD_MAX + 5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])

        if index < len(per_dataset_metadata):
            item = per_dataset_metadata[index]
            geometry = str(item.get("geometry", f"Dataset {index + 1}"))
            balance = "B" if item.get("balance") == "balanced" else "I"
            title = f"{geometry} | {balance} #{item.get('replicate', index)}"
        else:
            title = f"Dataset {index + 1}"
        ax.set_title(title, fontsize=5.5, pad=2, wrap=False)

    fig.tight_layout(pad=0.65)
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to: {output_path}")
    return output_path


def _run_self_checks() -> None:
    """Fast deterministic smoke tests for the geometry samplers and pipeline."""
    rng = np.random.default_rng(2026)
    for geometry in GEOMETRIES:
        red, blue = _sample_geometry(geometry, 9, 13, rng)
        assert red.shape == (9, 2), (geometry, red.shape)
        assert blue.shape == (13, 2), (geometry, blue.shape)
        assert np.isfinite(red).all(), geometry
        assert np.isfinite(blue).all(), geometry

    import tempfile

    with tempfile.TemporaryDirectory() as temp_dir:
        path_a = Path(temp_dir) / "a.npy"
        path_b = Path(temp_dir) / "b.npy"
        array_a = generate_datasets(
            path_a, points_per_dataset=20, seed=123, datasets_per_geometry=3
        )
        array_b = generate_datasets(
            path_b, points_per_dataset=20, seed=123, datasets_per_geometry=3
        )
        assert np.array_equal(array_a, array_b)
        assert array_a.shape == (len(GEOMETRIES) * 3, 20, 3)
        assert array_a[:, :, :2].min() >= COORD_MIN
        assert array_a[:, :, :2].max() <= COORD_MAX
        for row in array_a:
            assert np.count_nonzero(row[:, 2] == LABEL_RED) >= 1
            assert np.count_nonzero(row[:, 2] == LABEL_BLUE) >= 1
        metadata_path = path_a.with_name(f"{path_a.stem}_metadata.json")
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
        assert "uniform_blobs" not in GEOMETRIES
        assert "uniform_blobs" not in metadata["geometries"]
        assert all("instance_mode" not in item for item in metadata["datasets"])
        assert all("geometry_instances" not in item for item in metadata["datasets"])
        assert "instance_mode" not in metadata
        assert metadata["normalization"]["method"] == "isotropic_fit_bbox_centered"
        assert metadata["normalization"]["centers_bounding_box"] is True
        expected_center = (COORD_MIN + COORD_MAX) / 2.0
        for row in array_a:
            bbox_min = row[:, :2].min(axis=0)
            bbox_max = row[:, :2].max(axis=0)
            bbox_center = (bbox_min + bbox_max) / 2.0
            assert np.all(np.abs(bbox_center - expected_center) <= 1.0)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points-per-dataset", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--datasets-per-geometry", type=int, default=10)
    parser.add_argument("--noise-level", type=float, default=0.1)
    parser.add_argument(
        "--plots-per-row",
        type=int,
        default=10,
        help="Number of dataset panels per row in the contact sheet",
    )
    parser.add_argument("--output", type=Path, default=None, help="Output .npy path")
    parser.add_argument(
        "--skip-plot",
        action="store_true",
        help="Do not create the plot contact sheet",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic smoke tests and exit",
    )
    args = parser.parse_args()

    if args.self_test:
        _run_self_checks()
        print("Self-checks passed.")
        return

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    dataset_path = args.output or Path(
        f"synthetic_point_datasets_{args.points_per_dataset}point_{timestamp}.npy"
    )
    generate_datasets(
        filename=dataset_path,
        points_per_dataset=args.points_per_dataset,
        seed=args.seed,
        datasets_per_geometry=args.datasets_per_geometry,
        noise_level=args.noise_level,
    )
    if not args.skip_plot:
        plot_datasets(dataset_path, plots_per_row=args.plots_per_row)

if __name__ == "__main__":
    main()
