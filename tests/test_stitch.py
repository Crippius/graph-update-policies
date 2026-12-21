import numpy as np

from streaming.stitch import stitch


def make(first_window, n_windows, value, steps=60, horizon=24, stations=2):
    """A forecast file whose forecasts all equal `value`, over a shared series."""
    times = (np.datetime64("2022-01-01T00") + np.arange(steps).astype("timedelta64[h]")).astype("datetime64[ns]")
    y = np.arange(steps, dtype=np.float32)[:, None, None] * np.ones(
        (steps, stations, 2), np.float32
    )
    start = np.arange(first_window, first_window + n_windows)
    shape = (n_windows, horizon, stations)
    return {
        "times": times,
        "y": y,
        "mask": np.ones(y.shape, bool),
        "start": start,
        "uv": np.full(shape + (2,), value, np.float16),
        "speed": np.full(shape, value, np.float16),
        "es": np.full(shape, value, np.float16),
    }


def test_each_window_comes_from_the_model_active_then():
    base = make(first_window=1, n_windows=30, value=0)
    part1 = make(first_window=11, n_windows=20, value=1)
    part2 = make(first_window=21, n_windows=10, value=2)
    out = stitch(base, [part2, part1])  # given out of order on purpose
    assert out["start"].tolist() == list(range(1, 31))
    assert out["uv"][:, 0, 0, 0].tolist() == [0] * 10 + [1] * 10 + [2] * 10
