"""Train-time random crops of whole (optionally buffered) cells.

Fixed tiles always show the model the same windows of a cell, and with a
neighbour-context buffer the labelled pixels at a tile's *inner* edge get no
context on that side.  :class:`RandomCropDataset` instead loads the whole
``cell + 2*buffer`` sample and draws a new random ``crop_size`` window at
every access (translation augmentation), constrained to overlap the labelled
cell by a minimum fraction.

Crops expose ``tile_row_start`` / ``tile_col_start`` so the model masks the
buffer zone exactly as for grid tiles, but **not** ``source_height`` /
``source_width``: the grid tile-ownership mask does not apply to random
crops, so training metrics use every valid labelled pixel of the crop.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.data import Dataset

from geo_deep_learning.datasets.tiled_change_detection_dataset import crop_sample


def random_crop_start(
        size: int,
        crop: int,
        buffer: int,
        cell: int,
        min_cell_overlap: float,
        generator: torch.Generator | None = None,
) -> int:
    """Draw a crop origin along one axis.

    The crop ``[start, start + crop)`` is constrained to overlap the labelled
    cell ``[buffer, buffer + cell)`` by at least
    ``ceil(min_cell_overlap * min(crop, cell))`` pixels.

    Args:
        size: Length of the (buffered) source along the axis.
        crop: Crop length.
        buffer: Neighbour-context buffer on each side of the cell.
        cell: Length of the labelled (un-buffered) cell.
        min_cell_overlap: Minimum overlap with the cell, as a fraction of
            ``min(crop, cell)``, in ``[0, 1]``.
        generator: Optional RNG (tests); defaults to the global torch RNG,
            which PyTorch seeds differently in every DataLoader worker.
    """
    if size <= crop:
        return 0
    max_start = size - crop
    need = math.ceil(min_cell_overlap * min(crop, cell))
    low = max(0, buffer + need - crop)
    high = min(max_start, buffer + cell - need)
    if low > high:
        low, high = 0, max_start
    return int(torch.randint(low, high + 1, (1,), generator=generator).item())


class RandomCropDataset(Dataset):
    """Random ``crop_size`` crops of whole-cell samples of *dataset*.

    Args:
        dataset: Dataset whose ``__getitem__`` returns an **un-tiled** sample
            (the whole, optionally buffered, cell) for each of *indices*.
        indices: Indices of whole-cell entries in *dataset* (one per cell).
        crop_size: ``(height, width)`` of the crops.  Samples smaller than
            the crop are returned whole (the model pads them).
        min_cell_overlap: Minimum overlap of a crop with the labelled cell
            along each axis, as a fraction of ``min(crop, cell)``.
        crops_per_cell: Number of random crops drawn from each cell per epoch.
    """

    def __init__(
            self,
            dataset: Dataset,
            indices: Sequence[int],
            crop_size: tuple[int, int],
            min_cell_overlap: float = 0.5,
            crops_per_cell: int = 1,
    ) -> None:
        if not 0.0 <= min_cell_overlap <= 1.0:
            msg = f"min_cell_overlap must be in [0, 1], got {min_cell_overlap}"
            raise ValueError(msg)
        if crops_per_cell < 1:
            msg = f"crops_per_cell must be >= 1, got {crops_per_cell}"
            raise ValueError(msg)
        self.dataset = dataset
        self.crop_size = tuple(crop_size)
        self.min_cell_overlap = float(min_cell_overlap)
        # Same contract as torch.utils.data.Subset (used for sampler weights / logging).
        self.indices = list(indices) * crops_per_cell

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset[self.indices[index]]
        height, width = sample["image"].shape[-2:]
        crop_h, crop_w = self.crop_size
        buffer = int(sample.get("buffer_size", 0))
        cell_h = int(sample.get("cell_orig_height", height - 2 * buffer))
        cell_w = int(sample.get("cell_orig_width", width - 2 * buffer))

        row = random_crop_start(height, crop_h, buffer, cell_h, self.min_cell_overlap)
        col = random_crop_start(width, crop_w, buffer, cell_w, self.min_cell_overlap)
        return crop_sample(sample, row, col, self.crop_size)
