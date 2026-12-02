"""Tests of the draws in ``family_b`` (stage B, phase 2): the registered path (draw 1)
gives bit for bit the stored ``stageB/b3`` content; the tables of a draw; the mean
of the families of K draws.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/test_family_b_draws.py
-q -p no:cacheprovider --basetemp=...``
"""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import family_b as FB  # noqa: E402

PART = os.path.join(FB.B3, "family_part00of16.npz")


@pytest.mark.skipif(not os.path.exists(PART), reason="no stored family")
def test_registered_path_bit_for_bit():
    import boundary as B

    d = np.load(PART)
    tabs = json.loads(str(d["tables"]))
    grid = FB.grid_a()
    Fst, paths = FB.forb_stack(grid)
    assert {str(k): v for k, v in paths.items()} == tabs
    Fst1, paths1 = FB.forb_stack(grid, draw=1, root="/nonexistent")
    assert np.array_equal(Fst, Fst1, equal_nan=True) and paths1 == paths
    ms = json.loads(str(d["members"]))
    nodes = B.line_nodes()
    for q in (0, 7, len(ms) - 1):
        m = tuple(ms[q])
        assert np.array_equal(FB.member(m, Fst, grid, nodes), d["F"][q])
    bz = np.load(os.path.join(FB.B3, "basis.npz"))
    assert np.array_equal(FB.member(FB.M00, Fst, grid, nodes), bz["f00"])


def test_table_of_a_draw(tmp_path):
    import boundary as B

    d2 = tmp_path / "d2"
    os.makedirs(d2)
    assert FB.table_of(0.0, 0.0, draw=2, root=str(tmp_path)) is None
    p = B.table_path(str(d2), (0.0, 0.0), 0.0)
    np.savez(p, seed=np.asarray(20261202))
    assert FB.table_of(0.0, 0.0, draw=2, root=str(tmp_path)) == p
    assert FB.table_of(0.0, 0.0) != p                    # draw 1 untouched
    assert [FB.draw_seed(k) for k in (1, 2, 3, 4)] == [20261123, 20261202,
                                                        20261203, 20261204]
    assert FB.family_dir(1) == FB.B3
    assert FB.family_dir(3, "/x") == "/x/draw3"


def test_seed_of_a_draw_is_checked(tmp_path):
    """A registered table linked as draw 2 is refused (its seed is 20261123)."""
    import boundary as B

    grid = FB.grid_a()
    p = next(p for p in range(grid.n)
             if FB.table_of(float(grid.x[p]), float(grid.y[p])) is not None)
    d2 = tmp_path / "d2"
    os.makedirs(d2)
    os.symlink(FB.table_of(float(grid.x[p]), float(grid.y[p])),
               B.table_path(str(d2), (grid.x[p], grid.y[p]), 0.0))
    with pytest.raises(SystemExit, match="seed"):
        FB.forb_stack(grid, draw=2, root=str(tmp_path))


def test_mean_family(tmp_path, monkeypatch):
    tr = [(0.0, 0.0, 0.0, None, 0.0), (0.1, 60.0, 5.0, "E", 25.0)]
    ho = [(0.05, 30.0, 15.0, None, 0.0)]
    monkeypatch.setattr(FB, "used_lists", lambda: (tr, ho))
    monkeypatch.setattr(FB, "B3", str(tmp_path / "b3"))
    rng = np.random.default_rng(2)
    Fs = []
    for k in (1, 2, 3):
        d = FB.family_dir(k, str(tmp_path / "b4"))
        os.makedirs(d)
        F = rng.normal(size=(3, 2, 3, 4))
        Fs.append(F)
        np.savez(os.path.join(d, "family_part00of01.npz"), F=F,
                 kind=np.array(["t", "t", "h"]), index=np.array([0, 1, 0]),
                 tables=json.dumps({"0": f"draw{k}"}))
    Ftr, Fho, tr2, ho2, tabs = FB.mean_family(3, str(tmp_path / "b4"))
    assert np.allclose(Ftr, sum(F[:2] for F in Fs) / 3)
    assert np.allclose(Fho, sum(F[2:] for F in Fs) / 3)
    assert tabs == [{"0": "draw1"}, {"0": "draw2"}, {"0": "draw3"}]
    Ftr1, *_ = FB.mean_family(1, str(tmp_path / "b4"))
    assert np.array_equal(Ftr1, Fs[0][:2])
