"""Tests of the rule of G2.11b that reads r_s off the curves (synthetic curves).

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/test_g2_11b.py
-q -p no:cacheprovider --basetemp=...``
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2_11b as G  # noqa: E402


def curves(n=201, r_corr=30, r_common=25):
    r = np.arange(n)
    corr = np.where(r < r_corr, 0.5, 0.05)
    common = np.where(r < r_common, 0.01, 0.002)
    return corr, common


def test_r_s_exists():
    corr, common = curves()
    r_s, last = G.smooth_rank(corr, common)
    assert r_s == 30 and last == 180


def test_window_breaks():
    """A spike of the correlation inside the window moves r_s past the spike."""
    corr, common = curves()
    corr[45] = 0.2                       # inside 30 .. 50: the window breaks
    r_s, _last = G.smooth_rank(corr, common)
    assert r_s == 46
    common2 = curves()[1].copy()
    common2[40] = 0.004                  # the common part rises again at 40
    r_s2, _l = G.smooth_rank(curves()[0], common2)
    assert r_s2 == 41
    common3 = curves()[1].copy()
    common3[60] = 0.004                  # outside the window of r_s = 30: no effect
    assert G.smooth_rank(curves()[0], common3)[0] == 30


def test_no_r_s_up_to_the_last_judged_rank():
    """Good only from 181 on: r + 20 would pass the last rank, so no r_s."""
    corr, common = curves(r_corr=181, r_common=0)
    r_s, last = G.smooth_rank(corr, common)
    assert r_s is None and last == 180
    corr, common = curves(r_corr=180, r_common=0)
    assert G.smooth_rank(corr, common)[0] == 180
    corr = np.full(201, 0.5)
    corr[150:170] = 0.05                 # good on 20 ranks only: a window needs 21
    assert G.smooth_rank(corr, np.full(201, 0.002))[0] is None


def test_quote_is_in_the_copy():
    if not os.path.exists(G.COPY):
        import pytest
        pytest.skip("copy not available")
    t = G.gate_text()
    assert t.startswith("**2026-12-01. G2.11b") and "r_s is the smallest rank" in t
    assert "Phase 1f (the order" not in t
