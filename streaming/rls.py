"""Per-station recursive least squares correction of a frozen model's forecasts.
"""

import argparse
import time

import numpy as np

from streaming.labels import usable


def replay(uv, y, mask, start, lam, every=64, rho=100.0):
    """Replay the stream. Returns per-window error sums for the frozen and corrected forecasts, the final (a, b), and the log of updates.
    """
    n_windows, horizon, n_stations, n_channels = uv.shape
    shape = (horizon, n_stations, n_channels)
    theta = np.zeros(shape + (2,))
    theta[..., 0] = 1.0  # a = 1, b = 0
    P = np.broadcast_to(np.eye(2) / rho, shape + (2, 2)).copy()
    issue = start - 1  # step of each forecast's last input
    steps = np.arange(horizon)

    err_frozen = np.zeros((n_windows, n_stations))
    err_corrected = np.zeros((n_windows, n_stations))
    n_obs = np.zeros((n_windows, n_stations))
    log, absorbed = [], 0

    for i in range(n_windows):
        now = issue[i]
        if i % every == 0:
            n_usable = int(usable(issue[: i + 1], now).sum())
            for j in range(absorbed, n_usable):
                x_hat = uv[j].astype(np.float64)
                target = y[start[j] + steps].astype(np.float64)
                observed = mask[start[j] + steps]
                x = np.stack([x_hat, np.ones_like(x_hat)], -1)  # [H, N, C, 2]
                Px = np.einsum("hncij,hncj->hnci", P, x)
                gain = Px / (lam + np.einsum("hnci,hnci->hnc", x, Px))[..., None]
                resid = target - np.einsum("hnci,hnci->hnc", theta, x)
                new_theta = theta + gain * resid[..., None]
                new_P = (P - np.einsum("hnci,hncj->hncij", gain, Px)) / lam
                theta = np.where(observed[..., None], new_theta, theta)
                P = np.where(observed[..., None, None], new_P, P)
            if n_usable > absorbed:
                log.append((int(now), int(issue[n_usable - 1])))
                absorbed = n_usable
        target, observed = y[start[i] + steps], mask[start[i] + steps]
        x_hat = uv[i].astype(np.float64)
        corrected = theta[..., 0] * x_hat + theta[..., 1]
        err_frozen[i] = (np.abs(x_hat - target) * observed).sum((0, 2))
        err_corrected[i] = (np.abs(corrected - target) * observed).sum((0, 2))
        n_obs[i] = observed.sum((0, 2))
    return err_frozen, err_corrected, n_obs, theta, log


def main():
    import pandas as pd

    from streaming.station_error import station_table

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--forgetting", type=float, nargs="+", default=[1.0, 0.9999, 0.999, 0.99])
    parser.add_argument("--watch", nargs="+", default=["FLU", "BLA", "GES"])
    args = parser.parse_args()

    d = np.load(args.file)
    uv, y, mask, start, times = d["uv"], d["y"], d["mask"], d["start"], d["times"]
    year = times[start].astype("datetime64[Y]").astype(int) + 1970
    stations = list(station_table(args.data_dir).index)
    watch = [stations.index(s) for s in args.watch]

    for lam in args.forgetting:
        t0 = time.time()
        frozen, corrected, n_obs, _, _ = replay(uv, y, mask, start, lam)
        seconds = time.time() - t0

        def mae(err, rows=slice(None), cols=slice(None)):
            return err[rows][:, cols].sum() / n_obs[rows][:, cols].sum()

        print(f"\nforgetting {lam}  ({seconds:.0f} s on one CPU core)")
        rows = []
        for label, sel in [("all", year > 0)] + [(str(v), year == v) for v in np.unique(year)]:
            rows.append(
                {
                    "period": label,
                    "frozen": mae(frozen, sel),
                    "corrected": mae(corrected, sel),
                    "watched frozen": mae(frozen, sel, watch),
                    "watched corrected": mae(corrected, sel, watch),
                }
            )
        table = pd.DataFrame(rows).set_index("period")
        table["change %"] = 100 * (table.corrected / table.frozen - 1)
        table["watched change %"] = 100 * (table["watched corrected"] / table["watched frozen"] - 1)
        print(table.round(3).to_string())


if __name__ == "__main__":
    main()
