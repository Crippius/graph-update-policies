"""Which stations get worse over time, from the file of `streaming.predict`.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def station_table(data_dir):
    """Names of the 160 weather stations, in the order the dataset (sorted by id) gives them."""
    stations = pd.read_parquet(Path(data_dir) / "v020" / "stations.parquet").sort_index()
    return stations[stations.station_type == "meteo_station"]


def yearly_sums(path):
    """Summed absolute errors and counts per year and station, for January to October."""
    d = np.load(path)
    y, mask, start, times, uv = d["y"], d["mask"], d["start"], d["times"], d["uv"]
    horizon, n_stations = uv.shape[1], uv.shape[2]
    first = times[start].astype("datetime64[M]")
    keep = (first.astype("datetime64[M]").astype(int) % 12) < 10
    years = first.astype("datetime64[Y]").astype(int) + 1970
    sums = {}
    for i in range(0, len(start), 1000):
        steps = start[i : i + 1000, None] + np.arange(horizon)
        target, observed = y[steps], mask[steps]
        last, last_observed = (
            y[start[i : i + 1000] - 1][:, None],
            mask[start[i : i + 1000] - 1][:, None],
        )
        both = observed & last_observed
        parts = {
            "model": (np.abs(uv[i : i + 1000] - target) * observed).sum((1, 3)),
            "n_model": observed.sum((1, 3)),
            "persistence": (np.abs(last - target) * both).sum((1, 3)),
            "n_persistence": both.sum((1, 3)),
        }
        for year in np.unique(years[i : i + 1000][keep[i : i + 1000]]):
            rows = (years[i : i + 1000] == year) & keep[i : i + 1000]
            acc = sums.setdefault(year, {k: np.zeros(n_stations) for k in parts})
            for k, v in parts.items():
                acc[k] += v[rows].sum(0)
    return sums


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", type=Path, default=Path("logs/station_error"))
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    sums = yearly_sums(args.file)
    years = sorted(sums)
    stations = station_table(args.data_dir)
    n = len(sums[years[0]]["model"])
    assert len(stations) == n, f"{len(stations)} stations in the table, {n} in the forecasts"

    table = pd.DataFrame(index=stations.index)
    table["name"] = stations.station_name
    table["height"] = stations.station_height.round()
    for year in years:
        s = sums[year]
        table[f"model_{year}"] = s["model"] / s["n_model"]
        table[f"ratio_{year}"] = (s["model"] / s["n_model"]) / (
            s["persistence"] / s["n_persistence"]
        )
    ratios = table[[f"ratio_{y}" for y in years]].to_numpy()
    models = table[[f"model_{y}" for y in years]].to_numpy()
    table["ratio_slope"] = np.polyfit(years, ratios.T, 1)[0]
    table["model_slope"] = np.polyfit(years, models.T, 1)[0]

    centre = table.ratio_slope.median()
    spread = 1.4826 * (table.ratio_slope - centre).abs().median()
    table["z"] = (table.ratio_slope - centre) / spread
    table["flag"] = table.z > 3

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out.with_suffix(".csv"))

    print(f"years {years[0]}-{years[-1]}, January to October, {n} stations")
    print(f"ratio drift per year: median {centre:+.4f}, robust spread {spread:.4f}")
    print(f"stations drifting up by more than 3 spreads: {int(table.flag.sum())}")
    cols = ["name", "height", *[f"ratio_{y}" for y in years], "ratio_slope", "z"]
    print(f"\nlargest drift up:\n{table.nlargest(args.top, 'z')[cols].round(3).to_string()}")
    print(f"\nlargest drift down:\n{table.nsmallest(args.top, 'z')[cols].round(3).to_string()}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.hist(table.ratio_slope, bins=30)
    left.axvline(centre, color="k")
    left.set_xlabel("drift of model / persistence per year")
    left.set_ylabel("stations")
    right.scatter(table.height, table.ratio_slope, s=12, c=table.flag, cmap="coolwarm")
    right.set_xlabel("station height (m)")
    right.set_ylabel("drift per year")
    fig.savefig(args.out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(f"\nwrote {args.out.with_suffix('.csv')} and .png")


if __name__ == "__main__":
    main()
