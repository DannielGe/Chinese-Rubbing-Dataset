import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def compute_metrics(prediction, target, mask, include_lpips=True):
    error = (prediction - target)[mask]
    mse = float(np.mean(error ** 2))
    pred_ink = otsu_ink(prediction, mask)
    true_ink = otsu_ink(target, mask)
    iou, f1, recall = binary_scores(pred_ink, true_ink)
    return {
        "mae": float(np.mean(np.abs(error))),
        "psnr": 10 * math.log10(1 / max(mse, 1e-12)),
        "ssim": float(gaussian_ssim_map(prediction, target)[mask].mean()),
        "lpips": spatial_lpips(prediction, target, mask) if include_lpips else None,
        "ink_iou": iou,
        "ink_f1": f1,
        "ink_recall": recall,
        "edge_f1": edge_f1(prediction, target, mask, tolerance=2),
    }


def gaussian_ssim_map(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    sigma_x = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x * mu_x
    sigma_y = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y * mu_y
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return numerator / np.maximum(denominator, 1e-12)


def otsu_ink(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = np.clip(image[mask] * 255.0, 0, 255).astype(np.uint8)
    threshold, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (image * 255.0 <= threshold) & mask


def binary_scores(predicted: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    intersection = int(np.logical_and(predicted, target).sum())
    union = int(np.logical_or(predicted, target).sum())
    pred_count = int(predicted.sum())
    target_count = int(target.sum())
    iou = intersection / union if union else 1.0
    precision = intersection / pred_count if pred_count else float(target_count == 0)
    recall = intersection / target_count if target_count else float(pred_count == 0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(iou), float(f1), float(recall)


def edge_f1(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray, tolerance: int) -> float:
    pred_u8 = np.clip(prediction * 255.0, 0, 255).astype(np.uint8)
    target_u8 = np.clip(target * 255.0, 0, 255).astype(np.uint8)
    pred_edges = (cv2.Canny(pred_u8, 50, 150) > 0) & mask
    target_edges = (cv2.Canny(target_u8, 50, 150) > 0) & mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1, 2 * tolerance + 1))
    pred_dilated = cv2.dilate(pred_edges.astype(np.uint8), kernel) > 0
    target_dilated = cv2.dilate(target_edges.astype(np.uint8), kernel) > 0
    precision = np.logical_and(pred_edges, target_dilated).sum() / max(int(pred_edges.sum()), 1)
    recall = np.logical_and(target_edges, pred_dilated).sum() / max(int(target_edges.sum()), 1)
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


@lru_cache(maxsize=1)
def load_vgg_lpips():
    import lpips
    import torch

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()
    return model, device


def spatial_lpips(prediction, target, mask):
    import torch

    model, device = load_vgg_lpips()

    def rgb_tensor(gray):
        image = torch.as_tensor(gray, dtype=torch.float32, device=device)
        return (2 * image - 1)[None, None].repeat(1, 3, 1, 1)

    with torch.no_grad():
        distances = model(rgb_tensor(prediction), rgb_tensor(target), normalize=False)
        weights = torch.as_tensor(mask, dtype=torch.float32, device=device)[None, None]
        weights = torch.nn.functional.interpolate(weights, distances.shape[-2:], mode="nearest")
        return float((distances * weights).sum() / weights.sum().clamp_min(1))


def load_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return image.astype(np.float32) / 255.0


def load_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    return mask > 127


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("Valid mask is empty")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def resize_contain(image: np.ndarray, width: int, height: int) -> np.ndarray:
    source_h, source_w = image.shape
    scale = min(width / source_w, height / source_h)
    new_w = max(1, int(round(source_w * scale)))
    new_h = max(1, int(round(source_h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    canvas = np.ones((height, width), dtype=np.float32)
    x0 = (width - new_w) // 2
    y0 = (height - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def align_prediction_to_registered_canvas(prediction: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = mask_bbox(mask)
    aligned = np.ones(mask.shape, dtype=np.float32)
    aligned[y0:y1, x0:x1] = resize_contain(prediction, x1 - x0, y1 - y0)
    return aligned


def resize_long_edge(image: np.ndarray, longest_edge: int) -> np.ndarray:
    height, width = image.shape
    scale = longest_edge / max(height, width)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image, (new_width, new_height), interpolation=interpolation)


def evaluate(prediction_path, target_path, mask_path=None, include_lpips=True):
    prediction = load_gray(prediction_path)
    target = load_gray(target_path)
    if mask_path is None:
        target = resize_long_edge(target, 512)
        height, width = target.shape
        prediction = resize_contain(prediction, width, height)
        mask = np.ones_like(target, dtype=bool)
    else:
        mask = load_mask(mask_path)
        if mask.shape != target.shape:
            raise ValueError("Registered target and mask must have the same dimensions")
        prediction = align_prediction_to_registered_canvas(prediction, mask)
    return compute_metrics(prediction, target, mask, include_lpips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate one predicted rubbing against its reference.")
    parser.add_argument("prediction", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--mask", type=Path, help="Use a registered target and its native-resolution mask")
    parser.add_argument("--skip-lpips", action="store_true", help="Return null for LPIPS without loading VGG")
    args = parser.parse_args()
    scores = evaluate(args.prediction, args.target, args.mask, not args.skip_lpips)
    print(json.dumps(scores, indent=2))
