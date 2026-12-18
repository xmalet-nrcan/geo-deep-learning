"""Split / sampling / dataloader behaviour of ``RcmChangeDetectionDataModule``."""

import numpy as np
import pytest
import rasterio as rio
import torch
from rasterio.transform import from_origin
from torch.utils.data import Dataset

from geo_deep_learning.datamodules.rcm_change_detection_datamodule import (
    RcmChangeDetectionDataModule,
)
from geo_deep_learning.datasets.rcm_change_detection_dataset import Beams, SatellitePass
from geo_deep_learning.datasets.rcm_change_detection_predict_dataset import (
    RCMChangeDetectionOnPredictDataset,
)


class _FakeDataset(Dataset):
    def __init__(self, files: list[dict]) -> None:
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict:
        return {"image": torch.zeros(1, 2, 2), "index": index}


def _datamodule(tmp_path, files, **kwargs) -> RcmChangeDetectionDataModule:
    dm = RcmChangeDetectionDataModule(
        csv_root_folder=str(tmp_path),
        csv_file_name="unused.csv",
        patches_root_folder=str(tmp_path),
        batch_size=4,
        num_workers=0,
        **kwargs,
    )
    dm.dataset = _FakeDataset(files)
    dm._set_train_test_val_datasets()
    return dm


def test_split_ratios_are_train_val_test(tmp_path) -> None:
    files = [{"db_nbac_fire_id": i, "image": f"{i}.tif"} for i in range(1000)]
    dm = _datamodule(
        tmp_path,
        files,
        split_ratios=(0.6, 0.3, 0.1),
        split_on_columns="db_nbac_fire_id",
    )
    assert len(dm.train_dataset) == pytest.approx(600, abs=5)
    assert len(dm.val_dataset) == pytest.approx(300, abs=5)
    assert len(dm.test_dataset) == pytest.approx(100, abs=5)


def test_tiles_of_same_image_stay_in_one_split_without_split_column(tmp_path) -> None:
    files = [
        {"image": f"cell_{cell}.tif", "_tile_row": r, "_tile_col": 0}
        for cell in range(50)
        for r in range(4)
    ]
    dm = _datamodule(tmp_path, files, tile_size=(64, 64))
    owner = {}
    for name, subset in (
        ("train", dm.train_dataset),
        ("val", dm.val_dataset),
        ("test", dm.test_dataset),
    ):
        for idx in subset.indices:
            assert owner.setdefault(files[idx]["image"], name) == name


def _fire_of(dm, files) -> dict:
    return {
        files[idx]["db_nbac_fire_id"]: name
        for name, subset in (("train", dm.train_dataset), ("val", dm.val_dataset), ("test", dm.test_dataset))
        for idx in subset.indices
    }


def test_split_by_cells_does_not_depend_on_tiling(tmp_path) -> None:
    cells = [{"db_nbac_fire_id": i % 40, "image": f"cell_{i}.tif"} for i in range(200)]
    # Tiling yields a different number of tiles per cell depending on the fire.
    tiles = [
        {**cell, "_tile_row": r, "_tile_col": 0}
        for cell in cells
        for r in range(1 + cell["db_nbac_fire_id"] % 4)
    ]
    kwargs = {"split_on_columns": "db_nbac_fire_id", "tile_size": (64, 64)}
    untiled = _fire_of(_datamodule(tmp_path, cells, **kwargs), cells)
    tiled = _fire_of(_datamodule(tmp_path, tiles, **kwargs), tiles)
    assert tiled == untiled
    legacy = _fire_of(_datamodule(tmp_path, tiles, split_count_unit="tiles", **kwargs), tiles)
    assert legacy != untiled


class _CellDataset(_FakeDataset):
    """Whole buffered cells: 10x10 cell + 5 px buffer -> 20x20 sample."""

    def __getitem__(self, index: int) -> dict:
        return {
            "image": torch.zeros(2, 20, 20),
            "image_pre": torch.zeros(2, 20, 20),
            "mask": torch.zeros(1, 20, 20),
            "mask-common": torch.ones(1, 20, 20),
            "buffer_size": 5,
            "cell_orig_height": 10,
            "cell_orig_width": 10,
            "entry": self.files[index],
        }


def test_train_random_crop_yields_one_random_crop_per_cell(tmp_path) -> None:
    files = [
        {"db_nbac_fire_id": i, "image": f"cell_{i}.tif", "_tile_row": r, "_tile_col": c,
         "_source_h": 20, "_source_w": 20}
        for i in range(30)
        for r in (0, 8)
        for c in (0, 8)
    ]
    dm = RcmChangeDetectionDataModule(
        csv_root_folder=str(tmp_path), csv_file_name="unused.csv", patches_root_folder=str(tmp_path),
        num_workers=0, split_on_columns="db_nbac_fire_id", tile_size=(12, 12),
        train_random_crop=True, train_crop_min_cell_overlap=0.5,
    )
    dm.dataset = _CellDataset(files)
    dm._set_train_test_val_datasets()

    train = dm.train_dataset
    entries = [dm.dataset.files[idx] for idx in train.indices]
    assert len({e["image"] for e in entries}) == len(entries)
    assert all("_tile_row" not in e for e in entries)
    assert all("_tile_row" in dm.dataset.files[i] for i in dm.val_dataset.indices)

    origins = set()
    for _ in range(50):
        sample = train[0]
        r, c = sample["tile_row_start"], sample["tile_col_start"]
        assert sample["image"].shape[-2:] == (12, 12)
        assert sample["mask"].shape[-2:] == (12, 12)
        assert "source_height" not in sample  # no grid ownership on random crops
        # Overlap with the cell [5, 15) along each axis >= ceil(0.5 * 10) = 5 px.
        assert min(r + 12, 15) - max(r, 5) >= 5
        assert min(c + 12, 15) - max(c, 5) >= 5
        origins.add((r, c))
    assert len(origins) > 1


def test_dataloaders_work_with_zero_workers(tmp_path) -> None:
    files = [{"db_nbac_fire_id": i, "image": f"{i}.tif"} for i in range(20)]
    dm = _datamodule(tmp_path, files, split_on_columns="db_nbac_fire_id")
    for loader in (
        dm.train_dataloader(),
        dm.val_dataloader(),
        dm.test_dataloader(),
        dm.predict_dataloader(),
    ):
        next(iter(loader))


def test_burned_ratio_ignores_reject_and_nodata(tmp_path) -> None:
    # 2 burn, 2 unburn, 2 reject, 2 nodata → 2 / 4 labelled pixels.
    arr = np.array([[1, 1, 0, 0], [2, 2, 255, 255]], dtype=np.uint8)
    path = tmp_path / "mask.tif"
    with rio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=4,
        count=1,
        dtype="uint8",
        transform=from_origin(0, 2, 1, 1),
    ) as dst:
        dst.write(arr, 1)
    dm = _datamodule(tmp_path, [{"image": "a.tif"}] * 3)
    assert dm._tile_burned_ratio({"mask": str(path)}, {}) == pytest.approx(0.5)


def test_predict_metadata_tolerates_missing_csv_values() -> None:
    nan = float("nan")
    ds = object.__new__(RCMChangeDetectionOnPredictDataset)
    meta = ds._get_metadata(
        {
            "pair_id": nan,
            "event_id": 7.0,
            "event_start_date": nan,
            "event_end_date": "2024-07-01",
            "beam": Beams.A,
            "sat_pass": SatellitePass.ASCENDING,
            "group_id_pre": nan,
            "group_id_post": 3,
            "group_date_pre": None,
            "group_date_post": nan,
            "output_name": "out",
        }
    )
    assert (
        meta["pair_id"],
        meta["event_id"],
        meta["group_id_pre"],
        meta["group_id_post"],
    ) == (-1, 7, -1, 3)
    assert (
        meta["event_start_date"],
        meta["group_date_pre"],
        meta["group_date_post"],
    ) == ("", "", "")
