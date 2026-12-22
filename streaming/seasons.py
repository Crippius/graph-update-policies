"""Join one forecast file per season into a stream: each window comes from its season's model.
"""

import argparse
from pathlib import Path

import numpy as np

SEASONS = {
    "winter": (12, 1, 2),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
    "autumn": (9, 10, 11),
}


def season_of(times):
    """Index into SEASONS for each time stamp."""
    table = np.zeros(13, dtype=int)
    for i, months in enumerate(SEASONS.values()):
        table[list(months)] = i
    return table[times.astype("datetime64[M]").astype(int) % 12 + 1]


def combine(files):
    """`files` maps each season name to a loaded npz. Returns the dict to save."""
    base = files["winter"]
    season = season_of(base["times"][base["start"]])
    out = {k: np.empty_like(base[k]) for k in ("uv", "speed", "es")}
    for i, name in enumerate(SEASONS):
        d = files[name]
        same = all(np.array_equal(d[k], base[k]) for k in ("times", "start", "y"))
        assert same, f"{name}: not the same windows as winter"
        for k, joined in out.items():
            joined[season == i] = d[k][season == i]
    return {k: base[k] for k in ("times", "y", "mask", "start")} | out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("dir", type=Path)
    args = parser.parse_args()
    out = combine({name: np.load(args.dir / f"{name}.npz") for name in SEASONS})
    np.savez(args.out, **out)
    print(f"wrote {args.out}: {len(out['start'])} windows")


if __name__ == "__main__":
    main()
