"""Zero-shot Chronos-2 forecasts for windows of the frozen model's stream.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from chronos import BaseChronosPipeline
from tqdm import tqdm

from peakweather import PeakWeatherDataset
from streaming.predict import report

CONTEXT, HORIZON = 15 * 24, 24


def time_features(times):
    """Sine and cosine of the hour of day and of the day of year, for each time stamp."""
    hour = times.astype("datetime64[h]").astype(int) % 24
    day = times.astype("datetime64[D]").astype(int) - times.astype("datetime64[Y]").astype(
        "datetime64[D]"
    ).astype(int)
    day = day + 1 + hour / 24
    return {
        "sin_hours": np.sin(2 * np.pi * hour / 24),
        "cos_hours": np.cos(2 * np.pi * hour / 24),
        "sin_day": np.sin(2 * np.pi * day / 365),
        "cos_day": np.cos(2 * np.pi * day / 365),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frozen", help="file of streaming.predict, which gives the windows")
    parser.add_argument("out")
    parser.add_argument("--stride", type=int, default=11, help="forecast every n-th window")
    parser.add_argument("--windows", type=int, help="only the first n windows (local check)")
    parser.add_argument("--stations", type=int, help="only the first n stations (local check)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--model", default="amazon/chronos-2", help="Hugging Face id or folder")
    args = parser.parse_args()

    frozen = np.load(args.frozen)
    times, y, mask = frozen["times"], frozen["y"], frozen["mask"]
    start = frozen["start"][:: args.stride][: args.windows]
    first_target = times[start]

    root = os.path.join(os.environ.get("DATA_DIR", "data"), "v020")
    ds = PeakWeatherDataset(
        root=root,
        pad_missing_values=True,
        imputation_method="zero",
        compute_uv=True,
        freq="h",
        station_type="meteo_station",
    )
    obs, observed = ds.get_observations(as_numpy=True, return_mask=True)
    index = ds.observations.index.tz_localize(None).values.astype("datetime64[ns]")
    position = np.searchsorted(index, first_target)
    assert (index[position] == first_target).all(), "windows are not in the dataset"
    assert obs.shape[1] == y.shape[1], "different stations from the frozen file"

    names = list(ds.parameters)
    target = [names.index("wind_u"), names.index("wind_v")]
    others = [i for i in range(len(names)) if i not in target]
    # the target at the first forecast step must be the one the frozen file holds
    first = obs[position][:, :, target]
    assert np.allclose(first[mask[start]], y[start][mask[start]], atol=1e-3), (
        "windows are misaligned"
    )

    context = position[:, None] + np.arange(-CONTEXT, 0)
    features = time_features(index[context])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = BaseChronosPipeline.from_pretrained(args.model, device_map=device)

    n_stations = args.stations or obs.shape[1]
    uv = np.zeros((len(start), HORIZON, y.shape[1], 2), np.float16)
    for s in tqdm(range(n_stations), desc="stations"):
        if not mask[:, s].any():
            continue  # no data in the whole period
        x = np.where(observed[:, s], obs[:, s], np.nan)[context].astype(np.float32)  # [n, T, P]
        inputs = [
            {
                "target": torch.from_numpy(x[i][:, target].T.copy()),
                "past_covariates": {
                    f"param_{names[j]}": torch.from_numpy(x[i][:, j]) for j in others
                }
                | {k: torch.from_numpy(v[i].astype(np.float32)) for k, v in features.items()},
            }
            for i in range(len(start))
        ]
        quantiles, _ = pipeline.predict_quantiles(
            inputs, prediction_length=HORIZON, quantile_levels=[0.5], batch_size=args.batch_size
        )
        median = torch.stack(quantiles)[..., 0].transpose(-1, -2)  # [n, horizon, 2]
        uv[:, :, s] = median.float().cpu().numpy()

    steps = start[:, None] + np.arange(HORIZON)
    bad = ~np.isfinite(uv)
    print(
        f"{(bad.any(-1) & mask[steps].any(-1)).sum()} forecasts of observed values are not finite"
    )
    uv[bad] = 0
    out = {
        "times": times,
        "y": y,
        "mask": mask,
        "start": start,
        "uv": uv,
        "speed": np.linalg.norm(uv.astype(np.float32), axis=-1).astype(np.float16),
        "es": np.full(uv.shape[:-1], np.nan, np.float16),
    }
    report(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"wrote {args.out}: {len(start)} windows")


if __name__ == "__main__":
    main()
