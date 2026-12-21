import numpy as np

from streaming.labels import HORIZON
from streaming.rls import replay


def make_stream(n_windows=400, n_stations=3, gain=2.0, seed=0):
    """Truth is `gain` times the forecast plus noise, so the best correction is a = gain."""
    rng = np.random.default_rng(seed)
    n_steps = n_windows + HORIZON + 1
    truth = rng.normal(size=(n_steps, n_stations, 2)) * 3
    start = np.arange(1, n_windows + 1)
    steps = start[:, None] + np.arange(HORIZON)
    forecast = truth[steps] / gain + rng.normal(size=(n_windows, HORIZON, n_stations, 2)) * 0.1
    mask = np.ones(truth.shape, dtype=bool)
    return forecast.astype(np.float32), truth.astype(np.float32), mask, start


def test_only_labelled_forecasts_are_used():
    uv, y, mask, start = make_stream()
    *_, _, log = replay(uv, y, mask, start, lam=1.0)
    assert log
    for now, newest_issue in log:
        assert newest_issue + HORIZON <= now


def test_correction_reduces_error():
    uv, y, mask, start = make_stream()
    frozen, corrected, n_obs, _, _ = replay(uv, y, mask, start, lam=1.0)
    assert corrected[100:].sum() < 0.5 * frozen[100:].sum()


def test_matches_ridge_regression_without_forgetting():
    """Without forgetting, (a, b) is the ridge solution with prior (1, 0) on the labelled windows."""
    uv, y, mask, start = make_stream(n_windows=200, n_stations=1)
    rho = 100.0
    *_, theta, log = replay(uv, y, mask, start, lam=1.0, every=1, rho=rho)
    used = np.where(start - 1 <= log[-1][1])[0]
    for h, c in [(0, 0), (5, 1), (23, 0)]:
        x = uv[used, h, 0, c].astype(np.float64)
        target = y[start[used] + h, 0, c].astype(np.float64)
        X = np.stack([x, np.ones_like(x)], 1)
        ridge = np.linalg.solve(
            X.T @ X + rho * np.eye(2), X.T @ target + rho * np.array([1.0, 0.0])
        )
        assert np.allclose(theta[h, 0, c], ridge, atol=1e-6)
        assert 1.5 < ridge[0] < 2.0  # moves from 1 towards the true gain 2, held back by the prior
