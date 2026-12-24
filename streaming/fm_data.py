"""Windows of the frozen model's stream and their inputs, for the zero-shot foundation models.
"""

import os
from pathlib import Path

import numpy as np

from peakweather import PeakWeatherDataset

CONTEXT, HORIZON = 15 * 24, 24  # as in the paper's Chronos run


def time_features(times):
    """Sine and cosine of the hour of day and of the day of year, for each time stamp."""
    hour = times.astype("datetime64[h]").astype(int) % 24
    year_start = times.astype("datetime64[Y]").astype("datetime64[D]").astype(int)
    day = times.astype("datetime64[D]").astype(int) - year_start + 1 + hour / 24
    return {
        "sin_hours": np.sin(2 * np.pi * hour / 24),
        "cos_hours": np.cos(2 * np.pi * hour / 24),
        "sin_day": np.sin(2 * np.pi * day / 365),
        "cos_day": np.cos(2 * np.pi * day / 365),
    }


class Stream:
    """Every `stride`-th window of the frozen file, with the inputs the foundation models get.
    """

    def __init__(self, frozen_path, stride=11, windows=None, years=None):
        frozen = np.load(frozen_path)
        self.times, self.y, self.mask = frozen["times"], frozen["y"], frozen["mask"]
        self.start = frozen["start"][::stride][:windows]
        first_target = self.times[self.start]

        ds = PeakWeatherDataset(
            root=os.path.join(os.environ.get("DATA_DIR", "data"), "v020"),
            pad_missing_values=True,
            years=years,
            imputation_method="zero",
            compute_uv=True,
            freq="h",
            station_type="meteo_station",
        )
        self.obs, self.observed = ds.get_observations(as_numpy=True, return_mask=True)
        index = ds.observations.index.tz_localize(None).values.astype("datetime64[ns]")
        position = np.searchsorted(index, first_target)
        assert (index[position] == first_target).all(), "windows are not in the dataset"
        assert self.obs.shape[1] == self.y.shape[1], "different stations from the frozen file"

        names = list(ds.parameters)
        self.target = [names.index("wind_u"), names.index("wind_v")]
        others = [i for i in range(len(names)) if i not in self.target]
        self.others = others
        self.covariate_names = [names[i] for i in others]
        # the target at the first forecast step must be the one the frozen file holds
        first = self.obs[position][:, :, self.target]
        keep = self.mask[self.start]
        assert np.allclose(first[keep], self.y[self.start][keep], atol=1e-3), "misaligned windows"

        self.context = position[:, None] + np.arange(-CONTEXT, 0)
        steps = np.concatenate([self.context, position[:, None] + np.arange(HORIZON)], axis=1)
        features = time_features(index[steps])  # over the context and the horizon
        self.time_names = list(features)
        self.time = np.stack(list(features.values()), axis=1).astype(np.float32)  # [n, 4, T + H]
        self.n_stations = self.obs.shape[1]

    def active(self, station):
        """False for stations with no data in the whole period."""
        return bool(self.mask[:, station].any())

    def station(self, station):
        """Target [n, 2, T] and past covariates [n, P, T] of every window, NaN where missing."""
        x = np.where(self.observed[:, station], self.obs[:, station], np.nan)[self.context]
        x = x.astype(np.float32)
        return x[:, :, self.target].transpose(0, 2, 1), x[:, :, self.others].transpose(0, 2, 1)

    def finish(self, uv, out):
        """Saves forecasts `uv` [n, horizon, stations, 2] in the format of `streaming.predict`."""
        steps = self.start[:, None] + np.arange(HORIZON)
        bad = ~np.isfinite(uv)
        n_bad = (bad.any(-1) & self.mask[steps].any(-1)).sum()
        print(f"{n_bad} forecasts of observed values are not finite (set to 0)")
        uv[bad] = 0
        result = {
            "times": self.times,
            "y": self.y,
            "mask": self.mask,
            "start": self.start,
            "uv": uv,
            "speed": np.linalg.norm(uv.astype(np.float32), axis=-1).astype(np.float16),
            "es": np.full(uv.shape[:-1], np.nan, np.float16),  # quantiles, not samples
        }
        observed = self.mask[steps]
        error = np.abs(uv - self.y[steps])[observed].astype(np.float64).sum()
        print(f"velocity MAE {error / observed.sum():.3f} over {len(self.start)} windows")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **result)
        print(f"wrote {out}")
