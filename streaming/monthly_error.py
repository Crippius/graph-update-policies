"""Monthly error of the frozen model and of persistence, from the files of `streaming.predict`.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def monthly(path):
    d = np.load(path)
    y, mask, start, times = d["y"], d["mask"], d["start"], d["times"]
    uv, es = d["uv"], d["es"]
    horizon = uv.shape[1]
    rows = []
    for i in range(0, len(start), 1000):
        first = start[i : i + 1000]
        steps = first[:, None] + np.arange(horizon)
        target, observed = y[steps], mask[steps]
        both = observed.all(-1)
        # persistence repeats the last input for the whole horizon
        last, last_observed = y[first - 1][:, None], mask[first - 1][:, None]
        p_observed = observed & last_observed
        rows.append(
            pd.DataFrame(
                {
                    "month": times[first].astype("datetime64[M]"),
                    "model": (np.abs(uv[i : i + 1000] - target) * observed).sum((1, 2, 3)),
                    "n": observed.sum((1, 2, 3)),
                    "es": np.where(both, es[i : i + 1000], 0).sum((1, 2), dtype=np.float64),
                    "n_es": both.sum((1, 2)),
                    "persistence": (np.abs(last - target) * p_observed).sum((1, 2, 3)),
                    "n_persistence": p_observed.sum((1, 2, 3)),
                }
            )
        )
    s = pd.concat(rows).groupby("month").sum()
    return pd.DataFrame(
        {
            "model": s.model / s.n,
            "energy_score": s.es / s.n_es,
            "persistence": s.persistence / s.n_persistence,
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file")
    parser.add_argument("--out", type=Path, default=Path("logs/monthly_error"))
    args = parser.parse_args()

    table = monthly(args.file)
    table["ratio"] = table.model / table.persistence
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out.with_suffix(".csv"))

    for column in ("model", "ratio"):
        print(f"\n{column}, by year and calendar month")
        by_year = table[column].groupby([table.index.year, table.index.month]).first().unstack()
        print(by_year.round(3).to_string())

    fig, (top, bottom) = plt.subplots(2, sharex=True, figsize=(10, 6))
    top.plot(table.index, table.model, label="frozen model")
    top.plot(table.index, table.persistence, label="persistence")
    top.set_ylabel("velocity MAE (m/s)")
    top.legend()
    bottom.plot(table.index, table.ratio)
    bottom.set_ylabel("model / persistence")
    fig.savefig(args.out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(f"\nwrote {args.out.with_suffix('.csv')} and .png")


if __name__ == "__main__":
    main()
