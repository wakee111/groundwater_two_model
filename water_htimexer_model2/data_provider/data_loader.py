"""GEMS-GER raw-CSV data loader, training-only Z-score scaling, and lazy windows.

Strictly matches the baseline protocol (3,207 wells, 52->12, 16 dynamic channels,
1991-2007 training-only Z-score with ddof=0, identical train/val/test origins).
Models only receive the 16 dynamic channels (no well IDs or static attributes).
"""
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, BatchSampler, RandomSampler, SequentialSampler

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "GEMS-GER" / "dynamic"
FEATURES = [
    "HYRAS_pr", "HYRAS_tas", "HYRAS_tasmax", "HYRAS_tasmin", "HYRAS_hurs",
    "DWD_evapo_p", "DWD_evapo_r", "DWD_evapo_fao", "DWD_soil_moist", "DWD_soil_temp5cm",
    "ERA5_sro", "ERA5_ssro", "ERA5_sdwe", "ERA5_sm", "ERA5_sf", "GWL",
]
SPLITS = {
    "train": ("1991-01-01", "2007-12-31"),
    "validation": ("2008-01-01", "2012-12-31"),
    "test": ("2013-01-01", "2022-12-31"),
}
EXPECTED = {
    "train": (824, 2642568),
    "validation": (250, 801750),
    "test": (510, 1635570),
}


def origins_for(dates, split):
    candidates = np.arange(51, len(dates) - 12, dtype=np.int64)
    begin, end = map(np.datetime64, SPLITS[split])
    return candidates[(dates[candidates + 1] >= begin) & (dates[candidates + 12] <= end)]


class GroundwaterData:
    def __init__(self, logger=print):
        self.dates = pd.date_range("1991-01-07", "2022-12-26", freq="W-MON").to_numpy(dtype="datetime64[D]")
        files = sorted(DATA.glob("MW_*.csv"), key=lambda p: int(p.stem[3:]))
        if len(files) != 3207 or {p.stem for p in files} != {f"MW_{i}" for i in range(1, 3208)}:
            raise ValueError("Require exactly the complete MW_1..MW_3207 well set")
        assert len(self.dates) == 1669
        self.ids = [p.stem for p in files]
        self.train_mask = self.dates <= np.datetime64("2007-12-31")
        assert int(self.train_mask.sum()) == 887
        self.values = np.empty((3207, 1669, 16), dtype=np.float32)
        self.gwl = np.empty((3207, 1669), dtype=np.float64)
        self.mean = np.empty((3207, 16), dtype=np.float64)
        self.scale = np.empty_like(self.mean)
        self.input_hashes = []
        observed = 0
        constants = 0
        for well, path in enumerate(files):
            raw_bytes = path.read_bytes()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            frame = pd.read_csv(io.BytesIO(raw_bytes), index_col=0, float_precision="round_trip")
            if list(frame.columns) != ["GWL"] + FEATURES[:-1] + ["GWL_flag"]:
                raise ValueError(f"Unexpected original fields/order in {path.name}")
            dates = pd.to_datetime(frame.index, format="%Y-%m-%d").to_numpy(dtype="datetime64[D]")
            if not np.array_equal(dates, self.dates):
                raise ValueError(f"Unexpected/missing/duplicate weekly dates in {path.name}")
            raw = frame[FEATURES].to_numpy(dtype=np.float64)
            if raw.shape != (1669, 16) or not np.isfinite(raw).all():
                raise ValueError(f"Invalid or missing dynamic values in {path.name}")
            flags = frame.GWL_flag.astype(str).str.lower()
            if not flags.isin(["true", "false"]).all():
                raise ValueError(f"Invalid GWL_flag in {path.name}")
            train = raw[self.train_mask]
            mean = train.mean(axis=0)
            scale = train.std(axis=0, ddof=0)
            constant = (train.max(axis=0) == train.min(axis=0)) | (scale == 0)
            scale[constant] = 1.0
            self.mean[well], self.scale[well] = mean, scale
            self.values[well] = ((raw - mean) / scale).astype(np.float32)
            self.gwl[well] = raw[:, -1]
            self.input_hashes.append(digest)
            observed += int(flags.eq("true").sum())
            constants += int(constant.sum())
            if (well + 1) % 500 == 0:
                logger(f"Raw data integrity/scaler audit: {well + 1}/3207 wells")
        if not np.isfinite(self.values).all():
            raise FloatingPointError("Nonfinite externally normalized base data")
        self.origins = {split: origins_for(self.dates, split) for split in SPLITS}
        split_details = {}
        for split, origins in self.origins.items():
            assert (len(origins), len(origins) * 3207) == EXPECTED[split], split
            begin, end = map(np.datetime64, SPLITS[split])
            assert (self.dates[origins + 1] >= begin).all() and (self.dates[origins + 12] <= end).all()
            split_details[split] = {
                "origins_per_well": len(origins),
                "samples": len(origins) * 3207,
                "first_origin": str(self.dates[origins[0]]),
                "last_origin": str(self.dates[origins[-1]]),
                "first_target": str(self.dates[origins[0] + 1]),
                "last_target": str(self.dates[origins[-1] + 12]),
            }
        assert str(self.dates[self.origins["test"][0]]) == "2012-12-31"
        assert str(self.dates[self.origins["test"][-1]]) == "2022-10-03"
        self.digest = hashlib.sha256(
            "".join(f"{i}:{h}\n" for i, h in zip(self.ids, self.input_hashes)).encode()
        ).hexdigest()
        self.audit = {
            "dataset": "GEMS-GER, local CHANGELOG v5",
            "raw_dynamic_path": str(DATA),
            "input_sha256": self.digest,
            "well_count": 3207,
            "weeks_per_well": 1669,
            "first_date": str(self.dates[0]),
            "last_date": str(self.dates[-1]),
            "features_in_order": FEATURES,
            "GWL_flag_is_input": False,
            "well_id_is_input": False,
            "static_features_is_input": False,
            "scaler_fit_dates": ["1991-01-07", "2007-12-31"],
            "scaler_fit_weeks": 887,
            "scaler_ddof": 0,
            "constant_channel_count": constants,
            "observed_GWL_values": observed,
            "officially_imputed_GWL_values": 3207 * 1669 - observed,
            "splits": split_details,
            "X_shape": ["Batch", 52, 16],
            "Y_shape": ["Batch", 12, 1],
            "in_memory_base_bytes": (
                self.values.nbytes + self.gwl.nbytes + self.mean.nbytes + self.scale.nbytes
            ),
        }
        self.check_windows()

    def check_windows(self):
        for w in [0, 1603, 3206]:
            raw = pd.read_csv(
                DATA / f"{self.ids[w]}.csv", index_col=0, float_precision="round_trip"
            )[FEATURES].to_numpy(float)
            np.testing.assert_allclose(self.mean[w], raw[:887].mean(axis=0), rtol=1e-12, atol=1e-12)
            scale = raw[:887].std(axis=0, ddof=0)
            scale[(raw[:887].max(axis=0) == raw[:887].min(axis=0)) | (scale == 0)] = 1.0
            np.testing.assert_allclose(self.scale[w], scale, rtol=1e-12, atol=1e-12)
            for split in SPLITS:
                ds = WindowDataset(self, split)
                for position in [0, ds.n_origins - 1]:
                    x, y, metadata = ds[w * ds.n_origins + position]
                    well, origin = metadata.tolist()
                    assert well == w and origin == self.origins[split][position]
                    assert x.shape == (52, 16) and y.shape == (12, 1)
                    expected = ((raw[origin - 51 : origin + 1] - self.mean[w]) / self.scale[w]).astype(np.float32)
                    np.testing.assert_array_equal(x.numpy(), expected)
                    np.testing.assert_allclose(
                        y.numpy()[:, 0].astype(float) * self.scale[w, -1] + self.mean[w, -1],
                        raw[origin + 1 : origin + 13, -1],
                        rtol=0,
                        atol=2e-5,
                    )

    def checkpoint_metadata(self):
        return {
            "audit": self.audit,
            "well_ids": self.ids,
            "input_file_sha256": self.input_hashes,
            "scaler_mean": torch.from_numpy(self.mean.copy()),
            "scaler_std": torch.from_numpy(self.scale.copy()),
            "dates": [str(x) for x in self.dates],
            "forecast_origins": {s: torch.from_numpy(o.copy()) for s, o in self.origins.items()},
        }


class WindowDataset(Dataset):
    def __init__(self, data, split):
        self.data = data
        self.origins = data.origins[split]
        self.n_origins = len(self.origins)

    def __len__(self):
        return len(self.data.ids) * self.n_origins

    def __getitem__(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        scalar = indices.ndim == 0
        indices = np.atleast_1d(indices)
        wells = indices // self.n_origins
        origins = self.origins[indices % self.n_origins]
        times = origins[:, None] + np.arange(-51, 1)[None, :]
        targets = origins[:, None] + np.arange(1, 13)[None, :]
        x = torch.from_numpy(self.data.values[wells[:, None], times].copy())
        y = torch.from_numpy(self.data.values[wells[:, None], targets, -1:].copy())
        metadata = torch.from_numpy(np.stack((wells, origins), axis=1))
        return (x[0], y[0], metadata[0]) if scalar else (x, y, metadata)


def make_loader(data, split, batch_size=512, workers=2, seed=2024):
    dataset = WindowDataset(data, split)
    generator = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(dataset, generator=generator) if split == "train" else SequentialSampler(dataset)
    batches = BatchSampler(sampler, batch_size, drop_last=False)
    options = {
        "dataset": dataset,
        "batch_size": None,
        "sampler": batches,
        "num_workers": workers,
        "pin_memory": True,
    }
    if workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(**options)
