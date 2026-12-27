"""Optional cleanup of stray pixels and automatic checks of the finished sprite."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .pixelizer import PLAIN_BORDER_SHARE, border_mask, color_distances

_DETAIL_DISTANCE = 0.08
_DETAIL_SHARE = 0.004
_STRAY_DISTANCE = 0.15
_MIN_EDGE_PIXELS = 2


def _split(sprite: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
    rgba = np.array(sprite.convert("RGBA"))
    return rgba[..., :3], rgba[..., 3]


def _neighbors(grid: np.ndarray) -> np.ndarray:
    height, width = grid.shape
    padded = np.pad(grid, 1, constant_values=-1)
    return np.stack([
        padded[1 + dy:height + 1 + dy, 1 + dx:width + 1 + dx]
        for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy
    ], axis=-1)


def remove_stray_pixels(sprite: Image.Image) -> Tuple[Image.Image, int]:
    """Remove single pixels that share no color with their neighbors, and return the number removed.

    A pixel is replaced when at least 5 of its 8 neighbors share one similar color, or all 8 share any color.
    Rare colors that stand apart from the rest of the palette, such as eyes and jewelry, are kept.
    """
    rgb, alpha = _split(sprite)
    visible = alpha > 0
    if not visible.any():
        return sprite, 0
    palette, indices = np.unique(rgb[visible], axis=0, return_inverse=True)
    indices = indices.reshape(-1)
    counts = np.bincount(indices, minlength=len(palette))
    distances = color_distances(palette, palette)
    nearest = (distances + np.eye(len(palette)) * 10).min(1)
    is_detail = (nearest > _DETAIL_DISTANCE) & (counts <= max(4, visible.size * _DETAIL_SHARE))

    grid = np.full(visible.shape, -1)
    grid[visible] = indices
    around = _neighbors(grid)
    isolated = visible & ~(around == grid[..., None]).any(-1)

    ys, xs = np.nonzero(isolated)
    colors, nearby = grid[ys, xs], around[ys, xs]
    winners = np.sort(nearby, axis=1)[:, 3]
    votes = (nearby == winners[:, None]).sum(1)
    similar = (winners >= 0) & (votes >= 5) & (distances[colors, winners] <= _STRAY_DISTANCE)
    replace = ~is_detail[colors] & ((votes == 8) | similar)
    ys, xs, winners = ys[replace], xs[replace], winners[replace]
    rgb[ys, xs] = np.where(winners[:, None] >= 0, palette[winners], 0)
    alpha[ys, xs] = np.where(winners >= 0, alpha[ys, xs], 0)
    return Image.fromarray(np.dstack([rgb, alpha])).convert(sprite.mode), len(winners)


def _touched_edges(rgb: np.ndarray, visible: np.ndarray) -> Optional[List[str]]:
    """List the edges the subject touches, or None when the background is not plain or transparent.

    Expects a sprite from `pixelize`, which gives a plain background one exact color.
    """
    subject = visible
    opaque = visible.all()
    if opaque:
        border = rgb[border_mask(*visible.shape)]
        shades, counts = np.unique(border, axis=0, return_counts=True)
        if counts.max() < len(border) * PLAIN_BORDER_SHARE:
            return None
        subject = (rgb != shades[counts.argmax()]).any(-1)
    sides = {"top": subject[0], "bottom": subject[-1], "left": subject[:, 0], "right": subject[:, -1]}
    touched = [name for name, line in sides.items() if line.sum() >= _MIN_EDGE_PIXELS]
    if opaque and len(touched) == len(sides):
        return None
    return touched


def check_sprite(
    sprite: Image.Image,
    colors: int,
    palette: Optional[Sequence[Sequence[int]]] = None,
    background_removed: bool = False,
) -> Tuple[Dict[str, Any], List[str]]:
    """Check colors, transparency and the edges, and return the results with a list of problems."""
    rgb, alpha = _split(sprite)
    visible = alpha > 0
    used = {tuple(color) for color in np.unique(rgb[visible], axis=0).tolist()}
    problems: List[str] = []
    if palette:
        if used - {tuple(color) for color in palette}:
            problems.append("The image has colors that are not in the palette.")
    elif len(used) > colors:
        problems.append(f"The image has {len(used)} colors, more than the limit of {colors}.")
    if (visible & (alpha < 255)).any():
        problems.append("The image has partly transparent pixels.")
    if background_removed and not visible.any():
        problems.append("Background removal removed the whole image.")
    elif background_removed and visible.all():
        problems.append("Background removal found nothing to remove.")
    return {
        "colors": len(used),
        "transparent_percent": round(100 * float(1 - visible.mean())),
        "touches_edges": _touched_edges(rgb, visible),
    }, problems
