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
