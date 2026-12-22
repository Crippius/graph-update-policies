"""Compare a policy's stream with the frozen model's, window by window.

    python -m streaming.compare logs/predictions/seed0.npz logs/policies/finetune.npz [--cost S]
"""

import argparse

import numpy as np
import pandas as pd

from streaming.seasons import SEASONS, season_of
from streaming.station_error import station_table


def per_window(path):
    """First-target time, summed absolute velocity error and count per window and station, and
    summed Energy Score and count per window."""
    d = np.load(path)
    y, mask, start, uv, es = d["y"], d["mask"], d["start"], d["uv"], d["es"]
    horizon = uv.shape[1]
    err, n, e, n_e = [], [], [], []
    for i in range(0, len(start), 1000):
        steps = start[i : i + 1000, None] + np.arange(horizon)
        observed = mask[steps]
        both = observed.all(-1)
        err.append((np.abs(uv[i : i + 1000] - y[steps]) * observed).sum((1, 3)))
        n.append(observed.sum((1, 3)))
        e.append(np.where(both, es[i : i + 1000], 0).sum(1, dtype=np.float64))
        n_e.append(both.sum(1))
    return (
        d["times"][start],
        np.concatenate(err),
        np.concatenate(n),
        np.concatenate(e),
        np.concatenate(n_e),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frozen")
    parser.add_argument("policy")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--watch", nargs="+", default=["FLU", "BLA", "GES"])
    parser.add_argument("--cost", type=float, help="GPU seconds spent on updates")
    parser.add_argument(
        "--from", dest="since", help="first date to compare (default: first update)"
    )
    args = parser.parse_args()

    tf, ef, nf, esf, nef = per_window(args.frozen)
    tp, ep, npol, esp, nep = per_window(args.policy)
    # windows where the policy differs from the frozen model start at its first update
    differs = np.flatnonzero(~np.isclose(ep.sum(1), ef[np.searchsorted(tf, tp)].sum(1)))
    since = np.datetime64(args.since) if args.since else tp[differs[0]]
    keep_p = tp >= since
    index = np.searchsorted(tf, tp[keep_p])
    assert (tf[index] == tp[keep_p]).all()
    t = tp[keep_p]
    f_err, p_err = ef[index], ep[keep_p]
    f_n, p_n = nf[index], npol[keep_p]
    f_es, p_es = esf[index], esp[keep_p]
    f_nes, p_nes = nef[index], nep[keep_p]

    stations = list(station_table(args.data_dir).index)
    watch = [stations.index(s) for s in args.watch]
    year = t.astype("datetime64[Y]").astype(int) + 1970
    season = season_of(t)

    rows = []
    periods = [("all", year > 0)] + [(str(v), year == v) for v in np.unique(year)]
    periods += [(name, season == i) for i, name in enumerate(SEASONS)]
    for label, sel in periods:
        row = {
            "frozen": f_err[sel].sum() / f_n[sel].sum(),
            "policy": p_err[sel].sum() / p_n[sel].sum(),
            "frozen ES": f_es[sel].sum() / f_nes[sel].sum(),
            "policy ES": p_es[sel].sum() / p_nes[sel].sum(),
            "frozen watched": f_err[sel][:, watch].sum() / f_n[sel][:, watch].sum(),
            "policy watched": p_err[sel][:, watch].sum() / p_n[sel][:, watch].sum(),
        }
        rows.append({"period": label, **row})
    table = pd.DataFrame(rows).set_index("period")
    table["MAE change %"] = 100 * (table.policy / table.frozen - 1)
    table["ES change %"] = 100 * (table["policy ES"] / table["frozen ES"] - 1)
    table["watched change %"] = 100 * (table["policy watched"] / table["frozen watched"] - 1)
    print(f"windows from {since}, {len(t)} windows")
    print(table.round(3).to_string())
    if args.cost is not None:
        print(f"\nupdates cost {args.cost:.0f} GPU seconds ({args.cost / 60:.1f} minutes)")


if __name__ == "__main__":
    main()
