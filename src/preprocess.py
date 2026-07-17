"""Prepare BaiFDP images and create the fixed stratified data split."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = Path(os.getenv("BAI_DATA_DIR", ROOT / "dataset" / "original"))
DEFAULT_OUTPUT_DIR = ROOT / "models"

CATEGORY_DIRECTORIES = [
    ("geometric patterns", "geometric"),
    ("animal patterns", "animal"),
    ("antique-object patterns", "antique object"),
    ("plant patterns", "plant"),
    ("chinese-character patterns", "Chinese character"),
    ("combined patterns", "combined"),
]


def is_binary_image(image: Image.Image, threshold: float = 0.88) -> bool:
    """Detect near bitonal images by checking the black and white pixel share."""
    gray = image.convert("L")
    array = np.asarray(gray)
    near_black = (array < 30).sum()
    near_white = (array > 225).sum()
    return bool((near_black + near_white) / array.size > threshold)


def clean_binary_image(image: Image.Image) -> Image.Image:
    """Suppress compression artifacts and restore a clean bitonal image."""
    import cv2

    array = np.asarray(image.convert("L"))
    blurred = cv2.GaussianBlur(array, (3, 3), 0)
    cleaned = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        3,
    )
    return Image.fromarray(cleaned).convert("RGB")


def load_dataset(data_dir: Path) -> tuple[list[str], list[int], list[str]]:
    """Load image paths and labels using the public dataset directory names."""
    paths: list[str] = []
    labels: list[int] = []
    categories = [label for _, label in CATEGORY_DIRECTORIES]
    missing: list[str] = []
    for label_index, (directory_name, _) in enumerate(CATEGORY_DIRECTORIES):
        category_dir = data_dir / directory_name
        if not category_dir.is_dir():
            missing.append(directory_name)
            continue
        for path in sorted(category_dir.iterdir()):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                paths.append(str(path.resolve()))
                labels.append(label_index)
    if missing:
        raise FileNotFoundError(
            f"Missing dataset directories under {data_dir}: {', '.join(missing)}"
        )
    if not paths:
        raise ValueError(f"No supported images were found under {data_dir}")
    return paths, labels, categories


def preprocess_and_save(image_path: str, data_dir: Path, output_dir: Path) -> str:
    """Clean one image when needed and save it under the model workspace."""
    image = Image.open(image_path).convert("RGB")
    if is_binary_image(image):
        image = clean_binary_image(image)
    width, height = image.size
    size = min(max(width, height), 1024)
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    relative_path = Path(image_path).resolve().relative_to(data_dir.resolve())
    output_path = output_dir / "processed" / relative_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=95)
    return str(output_path.resolve())


def split_dataset(paths: list[str], labels: list[int]) -> tuple[list[int], list[int], list[int]]:
    """Create the fixed stratified 70, 15, and 15 percent split."""
    from sklearn.model_selection import StratifiedShuffleSplit

    paths_array = np.asarray(paths)
    labels_array = np.asarray(labels)
    first_split = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_indices, temporary_indices = next(first_split.split(paths_array, labels_array))
    temporary_labels = labels_array[temporary_indices]
    second_split = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    validation_relative, test_relative = next(
        second_split.split(temporary_indices, temporary_labels)
    )
    validation_indices = temporary_indices[validation_relative]
    test_indices = temporary_indices[test_relative]
    return train_indices.tolist(), validation_indices.tolist(), test_indices.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths, labels, categories = load_dataset(data_dir)
    print(f"Found {len(paths)} images across {len(categories)} categories")
    for index, category in enumerate(categories):
        print(f"  {category}: {labels.count(index)}")

    cleaned_paths = [
        preprocess_and_save(path, data_dir, output_dir) for path in paths
    ]
    train_indices, validation_indices, test_indices = split_dataset(cleaned_paths, labels)
    split_config = {
        "categories": categories,
        "paths": cleaned_paths,
        "labels": labels,
        "train_idx": train_indices,
        "val_idx": validation_indices,
        "test_idx": test_indices,
    }
    split_path = output_dir / "split.json"
    split_path.write_text(
        json.dumps(split_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved split configuration to {split_path}")


if __name__ == "__main__":
    main()
