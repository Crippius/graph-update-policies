"""Which forecasts may be used for updating at a given time."""

HORIZON = 24


def usable(issue_step, now, horizon=HORIZON):
    """True once every label of the forecast issued at `issue_step` has been observed.

    A forecast issued at step i covers steps i+1 to i+horizon.
    """
    return issue_step + horizon <= now
