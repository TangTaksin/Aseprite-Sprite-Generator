"""Downscale an AI image to a sprite by picking each cell's dominant color and building a detail-preserving palette."""

from typing import Optional, Tuple

import numpy as np
from PIL import Image

_SHADE_COUNT = 64
_SAMPLE_SIZE = 128
_KMEANS_ROUNDS = 12
_MERGE_STEP = 0.02
_WEIGHT_POWER = 0.75
_BACKGROUND_STEP = 0.02
PLAIN_BORDER_SHARE = 0.6
_DARK_LINE_WEIGHT = 1.5
_GRID_SHIFT_GAIN = 1.25

_RGB_TO_LMS = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
_LMS_TO_OKLAB = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
])


def _to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB (0-255) to OKLab, where distances closely match human perception."""
    c = rgb / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.cbrt(linear @ _RGB_TO_LMS.T) @ _LMS_TO_OKLAB.T


def _squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T, 0)


def color_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Perceptual distance between every color in a (N, 3) and b (M, 3)."""
    return np.sqrt(_squared_distances(_to_oklab(a.astype(np.float64)), _to_oklab(b.astype(np.float64))))


def build_palette(pixels: np.ndarray, colors: int) -> np.ndarray:
    """Select up to `colors` palette colors from pixels (N, 3) using deterministic k-means.

    Merges nearly indistinguishable shades first and downweights large regions so backgrounds do not crowd out small details.
    """
    unique, counts = np.unique(pixels, axis=0, return_counts=True)
    if len(unique) <= colors:
        return unique.astype(np.uint8)
    unique_lab = _to_oklab(unique.astype(np.float64))
    _, group = np.unique(np.round(unique_lab / _MERGE_STEP), axis=0, return_inverse=True)
    group = group.reshape(-1)
    sizes = np.bincount(group, counts)
    lab = np.stack([np.bincount(group, counts * unique_lab[:, axis]) / sizes for axis in range(3)], axis=1)
    weights = sizes ** _WEIGHT_POWER
    colors = min(colors, len(sizes))

    chosen = [int(np.argmax(sizes))]
    nearest = _squared_distances(lab, lab[chosen])[:, 0]
    for _ in range(colors - 1):
        chosen.append(int(np.argmax(nearest * weights)))
        nearest = np.minimum(nearest, _squared_distances(lab, lab[chosen[-1:]])[:, 0])

    centers = lab[chosen]
    for _ in range(_KMEANS_ROUNDS):
        labels = _squared_distances(lab, centers).argmin(1)
        totals = np.bincount(labels, weights, colors)
        used = totals > 0
        moved = centers.copy()
        for axis in range(3):
            moved[used, axis] = np.bincount(labels, weights * lab[:, axis], colors)[used] / totals[used]
        if np.allclose(moved, centers, atol=1e-5):
            break
        centers = moved

    return np.unique(unique[_squared_distances(unique_lab, centers).argmin(0)], axis=0).astype(np.uint8)


def apply_palette(pixels: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Map each pixel (N, 3) to its nearest color in the palette."""
    unique, inverse = np.unique(pixels, axis=0, return_inverse=True)
    lab, palette_lab = _to_oklab(unique.astype(np.float64)), _to_oklab(palette.astype(np.float64))
    return palette[_squared_distances(lab, palette_lab).argmin(1)][inverse.reshape(-1)]


def _dominant_colors(rgb: np.ndarray, cells: np.ndarray, opaque: np.ndarray, cell_count: int) -> np.ndarray:
    """Compute the mean color of the dominant color cluster in each cell, ignoring transparent background pixels.

    Shades darker than their cell count for more, so thin outlines survive.
    """
    height, width, _ = rgb.shape
    ys = np.arange(min(_SAMPLE_SIZE, height)) * height // min(_SAMPLE_SIZE, height)
    xs = np.arange(min(_SAMPLE_SIZE, width)) * width // min(_SAMPLE_SIZE, width)
    palette = build_palette(rgb[ys][:, xs].reshape(-1, 3), _SHADE_COUNT)
    reference = Image.new("P", (1, 1))
    reference.putpalette(palette.tobytes())
    shades = np.asarray(Image.fromarray(rgb).quantize(palette=reference, dither=Image.Dither.NONE)).reshape(-1)

    shade_count = len(palette)
    keys = (cells * shade_count + shades)[opaque]
    flat = rgb.reshape(-1, 3)[opaque]
    counts = np.bincount(keys, minlength=cell_count * shade_count)
    votes = counts.reshape(cell_count, shade_count)
    lightness = _to_oklab(palette.astype(np.float64))[:, 0]
    average = votes @ lightness / np.maximum(votes.sum(1), 1)
    weights = 1 + _DARK_LINE_WEIGHT * np.maximum(average[:, None] - lightness, 0)
    winners = (votes * weights).argmax(1) + np.arange(cell_count) * shade_count
    totals = np.maximum(counts[winners], 1)
    return np.stack([
        np.rint(np.bincount(keys, flat[:, channel], cell_count * shade_count)[winners] / totals) for channel in range(3)
    ], axis=1).astype(np.uint8)


def _cell_positions(rgb: np.ndarray, axis: int, cells: int) -> np.ndarray:
    """Assign each column (axis 1) or row (axis 0) to a cell.

    The grid moves by up to half a cell only when color changes line up clearly better there.
    """
    length = rgb.shape[axis]
    changes = np.abs(np.diff(rgb.astype(np.int32), axis=axis)).sum(axis=(1 - axis, 2))
    starts = -(-np.arange(cells + 1) * length // cells)

    def strength(shift: int) -> float:
        edges = starts + shift - 1
        return float(changes[edges[(edges >= 0) & (edges < length - 1)]].mean())

    reach = length // cells // 2
    shift = 0
    if reach:
        best = max(range(-reach, reach + 1), key=strength)
        if strength(best) > strength(0) * _GRID_SHIFT_GAIN:
            shift = best
    return np.clip((np.arange(length) - shift) * cells // length, 0, cells - 1)


def border_mask(height: int, width: int) -> np.ndarray:
    """Mark the outermost pixels of an image."""
    mask = np.ones((height, width), bool)
    mask[1:-1, 1:-1] = False
    return mask


def _flatten_background(pixels: np.ndarray, visible: np.ndarray, width: int, height: int) -> np.ndarray:
    """Give a plain background one exact color, because AI backgrounds vary slightly and turn into speckles.

    The background is the color shared by most of the image border. Images without one are returned unchanged.
    """
    border = border_mask(height, width).reshape(-1)
    shown = border & visible
    if shown.sum() < border.sum() * PLAIN_BORDER_SHARE:
        return pixels
    lab = _to_oklab(pixels.astype(np.float64))
    distance = np.sqrt(_squared_distances(lab, np.median(lab[shown], axis=0)[None])[:, 0])
    background = visible & (distance < _BACKGROUND_STEP)
    if (background & border).sum() < border.sum() * PLAIN_BORDER_SHARE:
        return pixels
    shades, counts = np.unique(pixels[background], axis=0, return_counts=True)
    flat = pixels.copy()
    flat[background] = shades[counts.argmax()]
    return flat


def pixelize(
    image: Image.Image,
    alpha: Optional[Image.Image],
    size: Tuple[int, int],
    colors: int,
    palette: Optional[np.ndarray] = None,
) -> Tuple[Image.Image, Optional[Image.Image]]:
    """Downscale an RGB image and binary alpha mask (0/255) to `size` using at most `colors` colors.

    A given `palette` (N, 3) is used as is and `colors` is ignored.
    """
    width, height = size
    source = (max(image.width, width), max(image.height, height))
    if source != image.size:
        image = image.resize(source, Image.Resampling.NEAREST)
        alpha = alpha.resize(source, Image.Resampling.NEAREST) if alpha is not None else None

    rgb = np.asarray(image)
    columns = _cell_positions(rgb, 1, width)
    rows = _cell_positions(rgb, 0, height)
    cells = (rows[:, None] * width + columns[None]).reshape(-1)
    count = width * height
    opaque = np.ones(cells.size, bool) if alpha is None else np.asarray(alpha).reshape(-1) >= 128

    visible = np.bincount(cells[opaque], minlength=count) * 2 >= np.bincount(cells, minlength=count)
    pixels = _dominant_colors(rgb, cells, opaque, count)
    pixels = _flatten_background(pixels, visible, width, height)
    if visible.any():
        if palette is None:
            palette = build_palette(pixels[visible], colors)
        pixels[visible] = apply_palette(pixels[visible], palette)
    pixels[~visible] = 0

    sprite = Image.fromarray(pixels.reshape(height, width, 3))
    if alpha is None:
        return sprite, None
    return sprite, Image.fromarray((visible.reshape(height, width) * 255).astype(np.uint8))
