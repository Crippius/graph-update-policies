import numpy as np

from streaming.seasons import SEASONS, combine, season_of


def test_every_month_in_one_season():
    months = sorted(m for ms in SEASONS.values() for m in ms)
    assert months == list(range(1, 13))


def test_season_of():
    times = np.array(["2022-01-15", "2022-04-01", "2022-07-31", "2022-11-30", "2022-12-01"])
    assert season_of(times.astype("datetime64[ns]")).tolist() == [0, 1, 2, 3, 0]


def make(value, steps=24 * 365, horizon=2):
    times = np.datetime64("2022-01-01T00", "ns") + np.arange(steps).astype("timedelta64[h]")
    start = np.arange(1, steps - horizon)
    n = len(start)
    return {
        "times": times,
        "y": np.zeros((steps, 1, 2), np.float32),
        "mask": np.ones((steps, 1, 2), bool),
        "start": start,
        "uv": np.full((n, horizon, 1, 2), value, np.float16),
        "speed": np.full((n, horizon, 1), value, np.float16),
        "es": np.full((n, horizon, 1), value, np.float16),
    }


def test_each_window_comes_from_its_seasons_model():
    files = {name: make(i) for i, name in enumerate(SEASONS)}
    out = combine(files)
    month = out["times"][out["start"]].astype("datetime64[M]").astype(int) % 12 + 1
    for i, months in enumerate(SEASONS.values()):
        chosen = np.isin(month, months)
        assert chosen.any()
        assert (out["uv"][chosen] == i).all() and (out["es"][chosen] == i).all()
