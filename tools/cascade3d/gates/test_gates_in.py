"""Tests of the loaders and the "in" scripts of G2.13(a) and G2.4(c) (order Z, Z2):
the lattices of ``b10_in``/``b11_in`` at a given k, and the refusals.  No cells.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/
test_gates_in.py -q -p no:cacheprovider --basetemp=...``
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import g2_13a_in as G13I  # noqa: E402
import lattice_in as LIN  # noqa: E402

need = pytest.mark.skipif(not os.path.isdir(LIN.B11), reason="b11_in absent")


@need
def test_step1_merges_36_altitudes_and_keeps_b10():
    import family_b as FB
    import u3_lattice_k as U3

    s, phi, h, U = LIN.step1(5)
    assert U.shape == (11, 24, 36, 31)
    assert np.allclose(h, FB.lattice_nodes(1)[2])
    (s1, p1, h1, U1), _o = U3.load(LIN.B10, "in")
    for kk, x in enumerate(h1):
        k2 = int(np.argmin(np.abs(h - x)))
        assert np.array_equal(U[:, :, k2], U1[:, :, kk, :31])


@need
def test_half_holds_step1_at_even_nodes():
    s, phi, h, U = LIN.step1(3)
    s2, p2, h2, U2 = LIN.half(3)
    assert U2.shape == (21, 48, 12, 29)
    for kk, x in enumerate(h2):
        k1 = int(np.argmin(np.abs(h - x)))
        assert np.array_equal(U2[::2, ::2, kk], U[:, :, k1])


@need
def test_offset_lattice_and_vertical():
    lats, Lu = LIN.off(5)
    assert set(lats) == set(LIN.DIRS)
    for o in LIN.DIRS:
        assert lats[o][3].shape == (11, 24, 12, 31)
    assert np.all(Lu["up"] == 25.0)
    assert np.all(Lu["down"] <= 25.0) and np.any(Lu["down"] < 25.0)


def test_cols_and_refusals(tmp_path):
    assert LIN.cols(0) == list(range(26))
    assert LIN.cols(5)[-1] == 30
    with pytest.raises(ValueError):
        LIN.cols(31)
    out = str(tmp_path)
    md, js = G13I.out_paths("X", 5, True, out)
    assert md.endswith("X_k05_preview.md")
    open(md, "w").close()
    with pytest.raises(SystemExit):
        G13I.out_paths("X", 5, True, out)
    with pytest.raises(SystemExit):
        G13I.out_paths("Y", 5, True, os.path.join(G13I.GATES, "anything"))


def test_header_says_preview():
    L = G13I.header("T", os.path.abspath(__file__), True, 5, "text")
    assert "preview" in L[0]
