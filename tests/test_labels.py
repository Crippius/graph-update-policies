import numpy as np

from streaming.labels import usable


def test_usable_only_after_last_label():
    assert not usable(100, now=123)  # label of step 124 not observed yet
    assert usable(100, now=124)


def test_usable_on_arrays():
    issued = np.arange(100, 105)
    assert usable(issued, now=126).tolist() == [True, True, True, False, False]
