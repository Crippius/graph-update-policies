"""Join forecast files of a policy into one stream.

    python -m streaming.stitch OUT.npz frozen.npz part1.npz part2.npz ...

The frozen file supplies the forecasts before the first part. Each part supplies the windows from
its first window up to the next part's first window (or its own end).
"""

import argparse

import numpy as np


def first_times(d):
    return d["times"][d["start"]]


def stitch(base, parts):
    """`base` and `parts` are loaded npz files. Returns the dict to save."""
    parts = sorted(parts, key=lambda p: first_times(p)[0])
    uv, speed, es, start = [], [], [], []

    def take(d, lo, hi):
        t = first_times(d)
        keep = (t >= lo) & (t < hi)
        # position of these windows in the base series
        position = np.searchsorted(base["times"], t[keep])
        assert (base["times"][position] == t[keep]).all()
        assert np.array_equal(d["y"][d["start"][keep]], base["y"][position]), "series differ"
        start.append(position)
        for name, out in (("uv", uv), ("speed", speed), ("es", es)):
            out.append(d[name][keep])

    infinity = np.datetime64("2200-01-01")  # nanosecond timestamps overflow after 2262
    boundaries = [first_times(p)[0] for p in parts] + [infinity]
    take(base, first_times(base)[0], boundaries[0])
    for p, hi in zip(parts, boundaries[1:]):
        take(p, first_times(p)[0], hi)
    return {
        "times": base["times"],
        "y": base["y"],
        "mask": base["mask"],
        "start": np.concatenate(start),
        "uv": np.concatenate(uv),
        "speed": np.concatenate(speed),
        "es": np.concatenate(es),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("frozen")
    parser.add_argument("parts", nargs="+")
    args = parser.parse_args()
    out = stitch(np.load(args.frozen), [np.load(p) for p in args.parts])
    np.savez(args.out, **out)
    print(f"wrote {args.out}: {len(out['start'])} windows")


if __name__ == "__main__":
    main()
