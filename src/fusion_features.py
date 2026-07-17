"""Extract aligned Qwen visual tokens and local handcrafted descriptors.

The output keeps an 8x8 spatial grid for both branches. This makes the
handcrafted descriptors spatially comparable with the frozen visual tokens
instead of reducing both branches to unrelated global vectors.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = os.getenv("QWEN3_VL_EMBEDDING_PATH")
DEFAULT_QWEN_REPO = os.getenv("QWEN3_VL_EMBEDDING_REPO")
DEFAULT_INSTRUCTION = (
    "Identify the Bai furniture decorative pattern as geometric, animal, "
    "antique-object, plant, Chinese-character, or combined."
)


def _uniform_lbp(gray: np.ndarray) -> np.ndarray:
    """Return rotation-invariant uniform LBP codes in ten bins."""
    padded = np.pad(gray, 1, mode="edge")
    center = padded[1:-1, 1:-1]
    neighbors = [
        padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:],
        padded[1:-1, 2:], padded[2:, 2:], padded[2:, 1:-1],
        padded[2:, :-2], padded[1:-1, :-2],
    ]
    bits = np.stack([n >= center for n in neighbors], axis=-1).astype(np.uint8)
    transitions = np.sum(bits != np.roll(bits, 1, axis=-1), axis=-1)
    ones = bits.sum(axis=-1)
    return np.where(transitions <= 2, ones, 9).astype(np.uint8)


def _glcm_features(gray: np.ndarray, levels: int = 16) -> np.ndarray:
    """Compute six GLCM statistics averaged over four directions."""
    if gray.shape[0] < 2 or gray.shape[1] < 2:
        return np.zeros(6, dtype=np.float32)
    quantized = np.minimum(gray.astype(np.int32) * levels // 256, levels - 1)
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    matrices = []
    for dy, dx in offsets:
        y0a, y1a = max(0, -dy), gray.shape[0] - max(0, dy)
        x0a, x1a = max(0, -dx), gray.shape[1] - max(0, dx)
        y0b, y1b = max(0, dy), gray.shape[0] - max(0, -dy)
        x0b, x1b = max(0, dx), gray.shape[1] - max(0, -dx)
        a = quantized[y0a:y1a, x0a:x1a].ravel()
        b = quantized[y0b:y1b, x0b:x1b].ravel()
        counts = np.bincount(a * levels + b, minlength=levels * levels)
        matrix = counts.reshape(levels, levels).astype(np.float64)
        matrix += matrix.T
        total = matrix.sum()
        if total > 0:
            matrices.append(matrix / total)
    if not matrices:
        return np.zeros(6, dtype=np.float32)

    p = np.mean(matrices, axis=0)
    i, j = np.indices(p.shape)
    diff = i - j
    contrast = np.sum(p * diff**2)
    dissimilarity = np.sum(p * np.abs(diff))
    homogeneity = np.sum(p / (1.0 + diff**2))
    asm = np.sum(p**2)
    energy = np.sqrt(asm)
    pi, pj = p.sum(axis=1), p.sum(axis=0)
    mui, muj = np.sum(np.arange(levels) * pi), np.sum(np.arange(levels) * pj)
    sdi = np.sqrt(np.sum(((np.arange(levels) - mui) ** 2) * pi))
    sdj = np.sqrt(np.sum(((np.arange(levels) - muj) ** 2) * pj))
    correlation = np.sum((i - mui) * (j - muj) * p) / max(sdi * sdj, 1e-12)
    return np.asarray(
        [contrast, dissimilarity, homogeneity, asm, energy, correlation],
        dtype=np.float32,
    )


def _patch_descriptor(patch: np.ndarray) -> np.ndarray:
    """Return Edge(9) + uniform LBP(10) + GLCM(6) descriptors."""
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = np.floor((angle % 180.0) / 22.5).astype(np.int32)
    edge_hist = np.bincount(bins.ravel(), weights=magnitude.ravel(), minlength=8)[:8]
    edge_hist = edge_hist / max(edge_hist.sum(), 1e-12)
    edge = np.concatenate([edge_hist, [magnitude.mean() / 255.0]]).astype(np.float32)

    lbp = _uniform_lbp(gray)
    lbp_hist = np.bincount(lbp.ravel(), minlength=10).astype(np.float32)
    lbp_hist /= max(lbp_hist.sum(), 1e-12)
    return np.concatenate([edge, lbp_hist, _glcm_features(gray)]).astype(np.float32)


def handcrafted_grid(image: Image.Image, grid_size: int) -> np.ndarray:
    """Extract one 25-dimensional handcrafted token per spatial cell."""
    arr = np.asarray(image.convert("RGB"))
    h, w = arr.shape[:2]
    y_edges = np.linspace(0, h, grid_size + 1, dtype=int)
    x_edges = np.linspace(0, w, grid_size + 1, dtype=int)
    tokens = []
    for row in range(grid_size):
        for col in range(grid_size):
            patch = arr[y_edges[row]:y_edges[row + 1], x_edges[col]:x_edges[col + 1]]
            tokens.append(_patch_descriptor(patch))
    return np.stack(tokens)


def visual_grid(embedder, image: Image.Image, grid_size: int) -> np.ndarray:
    """Extract layer-24 tokens and pool their native grid to grid_size x grid_size."""
    conversation = embedder.format_model_input(image=image.convert("RGB"))
    inputs = embedder._preprocess_inputs([conversation])
    inputs = {key: value.to(embedder.model.device) for key, value in inputs.items()}
    with torch.no_grad():
        output = embedder.model.get_image_features(
            inputs["pixel_values"], inputs["image_grid_thw"]
        )
        tokens = output.deepstack_features[2].to(torch.float32)

    grid = inputs["image_grid_thw"][0].detach().cpu().tolist()
    native_h, native_w = int(grid[1]) // 2, int(grid[2]) // 2
    if native_h * native_w != tokens.shape[0]:
        raise ValueError(
            f"Visual token count {tokens.shape[0]} does not match grid "
            f"{native_h}x{native_w}."
        )
    feature_map = tokens.reshape(native_h, native_w, -1).permute(2, 0, 1).unsqueeze(0)
    pooled = F.adaptive_avg_pool2d(feature_map, (grid_size, grid_size))
    return pooled.squeeze(0).permute(1, 2, 0).reshape(grid_size**2, -1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        required=DEFAULT_MODEL_PATH is None,
        help="Local Qwen3 VL Embedding model directory",
    )
    parser.add_argument(
        "--qwen-repo",
        default=DEFAULT_QWEN_REPO,
        required=DEFAULT_QWEN_REPO is None,
        help="Local clone of the Qwen3 VL Embedding source repository",
    )
    parser.add_argument("--output", default=str(ROOT / "models" / "fusion_tokens.pt"))
    parser.add_argument("--grid-size", type=int, default=8)
    parser.add_argument("--max-pixels", type=int, default=3686400)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    args = parser.parse_args()

    sys.path.insert(0, args.qwen_repo)
    try:
        from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
    except ImportError:
        from scripts.qwen3_vl_embedding import Qwen3VLEmbedder

    with open(ROOT / "models" / "split.json", "r", encoding="utf-8") as handle:
        split = json.load(handle)

    embedder = Qwen3VLEmbedder(
        model_name_or_path=args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=f"cuda:{args.gpu}",
        attn_implementation="sdpa",
        default_instruction=args.instruction,
        max_pixels=args.max_pixels,
    )

    visual, handcrafted = [], []
    for path in tqdm(split["paths"], desc="Extracting aligned fusion tokens"):
        image = Image.open(path).convert("RGB")
        visual.append(visual_grid(embedder, image, args.grid_size).astype(np.float16))
        handcrafted.append(handcrafted_grid(image, args.grid_size))

    payload = {
        "visual": torch.from_numpy(np.stack(visual)),
        "handcrafted": torch.from_numpy(np.stack(handcrafted)),
        "labels": torch.tensor(split["labels"], dtype=torch.long),
        "train_idx": torch.tensor(split["train_idx"], dtype=torch.long),
        "val_idx": torch.tensor(split["val_idx"], dtype=torch.long),
        "test_idx": torch.tensor(split["test_idx"], dtype=torch.long),
        "categories": split["categories"],
        "grid_size": args.grid_size,
        "handcrafted_dim": 25,
        "visual_layer": "Qwen3-VL deepstack_features[2] (ViT layer 24)",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"Saved aligned tokens to {output}")
    print(f"Visual: {tuple(payload['visual'].shape)}")
    print(f"Handcrafted: {tuple(payload['handcrafted'].shape)}")


if __name__ == "__main__":
    main()
