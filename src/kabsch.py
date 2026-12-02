"""Prototype structural alignment from connected-component corner centroids.

Usage:
    python test.py fixed.png moving.png --output-dir alignment_output
"""

import argparse
from dataclasses import dataclass
from itertools import permutations
import sys
from pathlib import Path

import cv2
import numpy as np


SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocess import preprocess  # noqa: E402
from register import register_pair, rotate_translate  # noqa: E402


@dataclass
class AlignmentResult:
    fixed_binary: np.ndarray
    moving_binary: np.ndarray
    fixed_structure: np.ndarray
    moving_structure: np.ndarray
    registered_structure: np.ndarray
    registered_moving: np.ndarray
    fixed_corners: np.ndarray
    moving_corners: np.ndarray
    initial_parameters: np.ndarray
    parameters: np.ndarray
    initial_error: float
    refined_error: float


def binarize_labels(labels: np.ndarray) -> np.ndarray:
    """Convert a connected-component label image to a binary foreground mask."""
    return np.where(labels > 0, 255, 0).astype(np.uint8)


def component_centroids(labels: np.ndarray) -> np.ndarray:
    """Return component centroids as (x, y) coordinates."""
    label_count = int(labels.max()) + 1
    if label_count == 1:
        return np.empty((0, 2), dtype=np.float32)

    counts = np.bincount(labels.ravel(), minlength=label_count)
    row_sums = np.zeros(label_count, dtype=np.float64)
    column_sums = np.zeros(label_count, dtype=np.float64)
    columns = np.arange(labels.shape[1], dtype=np.float64)
    for row, label_row in enumerate(labels):
        row_counts = np.bincount(label_row, minlength=label_count)
        row_sums += row * row_counts
        column_sums += np.bincount(label_row, weights=columns, minlength=label_count)

    foreground = counts[1:] > 0
    return np.column_stack(
        (
            column_sums[1:][foreground] / counts[1:][foreground],
            row_sums[1:][foreground] / counts[1:][foreground],
        )
    ).astype(np.float32)


def corner_centroids(centroids: np.ndarray) -> np.ndarray:
    """Select the centroid furthest in each horizontal and vertical direction."""
    if len(centroids) < 4:
        raise ValueError("At least four connected components are required to create a structure.")

    corners = centroids[
        [
            np.argmin(centroids[:, 0]),  # leftmost
            np.argmax(centroids[:, 0]),  # rightmost
            np.argmin(centroids[:, 1]),  # topmost
            np.argmax(centroids[:, 1]),  # bottommost
        ]
    ]
    corners = np.unique(corners, axis=0)
    if len(corners) < 3:
        raise ValueError("The corner centroids must contain at least three distinct components.")
    return corners


def create_structure(
    labels: np.ndarray,
    marker_radius: int = 7,
    line_thickness: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a polygonal structure from the extreme component centroids."""
    binary_labels = binarize_labels(labels)
    centroids = component_centroids(labels)
    corners = corner_centroids(centroids)

    center = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
    ordered_corners = corners[np.argsort(angles)]
    polygon = np.rint(ordered_corners).astype(np.int32).reshape((-1, 1, 2))

    structure = np.zeros_like(binary_labels)
    cv2.polylines(structure, [polygon], isClosed=True, color=255, thickness=line_thickness)
    for point in polygon[:, 0]:
        cv2.circle(structure, tuple(point), marker_radius, 255, thickness=-1)

    return binary_labels, structure, ordered_corners


def registration_matrix(parameters: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Create the destination-to-source matrix expected by rotate_translate."""
    translation_x, translation_y, theta = parameters
    height, width = shape
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    return np.array(
        [
            [cos_theta, -sin_theta, center_x - cos_theta * center_x + sin_theta * center_y + translation_x],
            [sin_theta, cos_theta, center_y - sin_theta * center_x - cos_theta * center_y + translation_y],
        ],
        dtype=np.float32,
    )


def estimate_registration_parameters(
    fixed_corners: np.ndarray,
    moving_corners: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Estimate a rigid fixed-to-moving transform from unordered corner points."""
    if len(fixed_corners) != len(moving_corners):
        raise ValueError("Both structures must have the same number of corner centroids.")

    best_error = np.inf
    best_matrix = None
    for order in permutations(range(len(moving_corners))):
        candidate = moving_corners[list(order)]
        matrix, _ = cv2.estimateAffinePartial2D(fixed_corners, candidate, method=cv2.LMEDS)
        if matrix is None:
            continue

        scale = np.hypot(matrix[0, 0], matrix[1, 0])
        if scale == 0:
            continue
        rotation = matrix[:, :2] / scale
        translation = candidate.mean(axis=0) - rotation @ fixed_corners.mean(axis=0)
        transformed = fixed_corners @ rotation.T + translation
        error = np.mean(np.sum((transformed - candidate) ** 2, axis=1))
        if error < best_error:
            best_error = error
            best_matrix = np.column_stack((rotation, translation))

    if best_matrix is None:
        raise ValueError("Could not estimate a transform from the corner centroids.")

    theta = np.arctan2(best_matrix[1, 0], best_matrix[0, 0])
    height, width = shape
    center = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    translation = best_matrix[:, 2] - center + best_matrix[:, :2] @ center
    return np.array([translation[0], translation[1], theta], dtype=np.float64)


def extract_structure(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run preprocessing and create a binary-label corner-centroid structure."""
    _, _, labels, _ = preprocess(image)
    return create_structure(labels)


def structure_error(fixed_structure: np.ndarray, moving_structure: np.ndarray, parameters: np.ndarray) -> float:
    """Measure how well a parameter set aligns the two generated structures."""
    matrix = registration_matrix(parameters, moving_structure.shape)
    registered = rotate_translate(moving_structure, matrix)
    return float(np.mean((registered.astype(np.float32) - fixed_structure) ** 2))


def align_images(
    fixed: np.ndarray,
    moving: np.ndarray,
    learning_rate: float = 1e-5,
    iterations: int = 100,
) -> AlignmentResult:
    """Align a moving image with the structural-registration pipeline."""
    if fixed.shape != moving.shape:
        raise ValueError("Fixed and moving images must have the same dimensions.")

    fixed_binary, fixed_structure, fixed_corners = extract_structure(fixed)
    moving_binary, moving_structure, moving_corners = extract_structure(moving)
    initial_parameters = estimate_registration_parameters(
        fixed_corners,
        moving_corners,
        moving.shape,
    )
    refined_parameters = register_pair(
        fixed_structure,
        moving_structure,
        translation_x=initial_parameters[0],
        translation_y=initial_parameters[1],
        theta=initial_parameters[2],
        learning_rate=learning_rate,
        iterations=iterations,
    )
    initial_error = structure_error(fixed_structure, moving_structure, initial_parameters)
    refined_error = structure_error(fixed_structure, moving_structure, refined_parameters)
    parameters = refined_parameters if refined_error < initial_error else initial_parameters
    matrix = registration_matrix(parameters, moving.shape)
    return AlignmentResult(
        fixed_binary=fixed_binary,
        moving_binary=moving_binary,
        fixed_structure=fixed_structure,
        moving_structure=moving_structure,
        registered_structure=rotate_translate(moving_structure, matrix),
        registered_moving=rotate_translate(moving, matrix),
        fixed_corners=fixed_corners,
        moving_corners=moving_corners,
        initial_parameters=initial_parameters,
        parameters=parameters,
        initial_error=initial_error,
        refined_error=refined_error,
    )


def save_image(output_dir: Path, name: str, image: np.ndarray) -> None:
    path = output_dir / name
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path, help="Reference image path")
    parser.add_argument("moving", type=Path, help="Image to align to the reference")
    parser.add_argument("--output-dir", type=Path, default=Path("alignment_output"))
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    fixed = cv2.imread(str(arguments.fixed), cv2.IMREAD_GRAYSCALE)
    moving = cv2.imread(str(arguments.moving), cv2.IMREAD_GRAYSCALE)
    if fixed is None or moving is None:
        raise ValueError("Both input paths must be readable images.")
    result = align_images(
        fixed,
        moving,
        learning_rate=arguments.learning_rate,
        iterations=arguments.iterations,
    )

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    save_image(arguments.output_dir, "fixed_binary_labels.png", result.fixed_binary)
    save_image(arguments.output_dir, "moving_binary_labels.png", result.moving_binary)
    save_image(arguments.output_dir, "fixed_structure.png", result.fixed_structure)
    save_image(arguments.output_dir, "moving_structure.png", result.moving_structure)
    save_image(arguments.output_dir, "registered_structure.png", result.registered_structure)
    save_image(arguments.output_dir, "registered_moving.png", result.registered_moving)

    print(f"Fixed corners: {result.fixed_corners}")
    print(f"Moving corners: {result.moving_corners}")
    print(f"Initial parameters (x, y, angle radians): {result.initial_parameters}")
    print(f"Structure error, initial/refined: {result.initial_error:.2f}/{result.refined_error:.2f}")
    print(
        "Registration parameters "
        f"(x, y, angle radians): {result.parameters}"
    )
    print(f"Wrote alignment artifacts to {arguments.output_dir}")


if __name__ == "__main__":
    main()
