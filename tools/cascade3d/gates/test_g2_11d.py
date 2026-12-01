"""Tests of G2.11d's code (stage A, phase 1g; no solve): the gate script on synthetic
solve directories, the deficit file of the runner, the carriage of a residual.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/test_g2_11d.py
-q -p no:cacheprovider --basetemp=...``
"""

import hashlib
import json
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2_11d as G  # noqa: E402

BATCH = (("0c", "1c", "1s", "2c", "2s"), ("3c", "3s", "4c", "4s"),
         ("5c", "5s", "6c", "6s"), ("7c", "7s", "8c", "8s"))
GUARD = {"shape": 0.1, "integral": 0.1, "loss": 0.1, "simpson": None}
I0, FG = np.ones((3, 4, 5)), np.ones((3, 2))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write_tangents(d, dsha, primal=(I0, FG)):
    os.makedirs(d, exist_ok=True)
    for t, orders in zip(G.TAGS, BATCH):
        cost = {"boundary": {"deficit_sha256": dsha}, "M": 8, "ks_sha256": G.KS_SHA,
                "guard": GUARD}
        np.savez(os.path.join(d, f"tangents_{t}.npz"), cost_json=json.dumps(cost),
                 orders=np.array([int(o[:-1]) for o in orders]),
                 parts=np.array([o[-1] for o in orders]), I=primal[0],
                 F_ground=primal[1])


def setup(tmp_path, dkk21, dkk50, bad_primal=False, bad_sha=False):
    rng = np.random.default_rng(1)
    phi_0 = rng.uniform(1, 2, (4, 10, 10))
    pc_b = phi_0[..., None] * rng.uniform(0.3, 0.95, (4, 10, 10, 12))
    bands = 0.1 * 10.0 ** (np.arange(11) / 5.0)
    fz = tmp_path / "frozen"
    write_tangents(str(fz), "x")
    np.savez(fz / "cells_M8.npz", phi_cut=pc_b, phi_0=phi_0, e_band_edges_GeV=bands)
    root = tmp_path / "root"
    os.makedirs(root / "inputs")
    for r, dkk in ((21, dkk21), (50, dkk50)):
        p = root / "inputs" / f"resid_r{r}.npz"
        np.savez(p, Dc=np.zeros(3), info_json=json.dumps(
            {"member": [0.05, 30.0, 4.2875, "up", 17.5], "max_entry_B0": 2.8e-3}))
        pr = (I0 * (1 + 1e-15), FG) if (bad_primal and r == 50) else (I0, FG)
        write_tangents(str(root / f"r{r}"), "bad" if (bad_sha and r == 21)
                       else sha(p), pr)
        np.savez(root / f"r{r}" / "cells_M8.npz",
                 phi_cut=phi_0[..., None] + dkk * pc_b, phi_0=phi_0)
    cp = tmp_path / "COPY.md"
    cp.write_text("x\n**2026-12-01. G2.11d, written before its run.** text\n"
                  "- **Pass: at r = 21 the largest |ΔK|/K over the 4800 cells is at "
                  "most 0.1%.**\n\n**The split of the envelope** y\n")
    return ["--root", str(root), "--frozen", str(fz), "--outdir",
            str(tmp_path / "out"), "--copy", str(cp), "--no-recompute"]


def read(tmp_path):
    return json.load(open(tmp_path / "out" / "G2.11d.json"))


def test_pass(tmp_path):
    assert G.main(setup(tmp_path, 4e-4, 2e-4)) == 0
    r = read(tmp_path)
    assert r["verdict"] == "PASS" and "near 21 modes" in r["what_follows"]
    e = r["ranks"]["21"]
    assert abs(e["max_abs_dKK"] - 4e-4) < 1e-15 and e["n_above_1e-3"] == 0
    assert e["n_above_5e-4"] == 0 and abs(e["ratio_max_dKK_to_max_entry"]
                                          - 4e-4 / 2.8e-3) < 1e-12


def test_fail_at_21_within_at_50(tmp_path):
    assert G.main(setup(tmp_path, -2e-3, 8e-4)) == 1
    r = read(tmp_path)
    assert r["verdict"] == "FAIL" and "near 50 modes" in r["what_follows"]
    assert r["ranks"]["21"]["n_above_1e-3"] == 4800
    assert r["ranks"]["21"]["at"]["dKK"] < 0


def test_both_above(tmp_path):
    assert G.main(setup(tmp_path, 2e-3, 1.5e-3)) == 1
    assert "stop the altitude treatment" in read(tmp_path)["what_follows"]


def test_refusals(tmp_path):
    args = setup(tmp_path, 1e-4, 1e-4)
    assert G.main(args) == 0
    with pytest.raises(SystemExit):
        G.main(args)                                    # never overwritten


def test_primal_and_deficit_hash(tmp_path):
    with pytest.raises(SystemExit, match="primal"):
        G.main(setup(tmp_path / "a", 1e-4, 1e-4, bad_primal=True))
    with pytest.raises(SystemExit, match="deficit sha256"):
        G.main(setup(tmp_path / "b", 1e-4, 1e-4, bad_sha=True))


def test_quote_in_the_copy():
    if not os.path.exists(G.COPY):
        pytest.skip("copy not available")
    t = G.gate_text()
    assert t.startswith("**2026-12-01. G2.11d") and "The split of the envelope" not in t


def test_deficit_file_round_trip(tmp_path):
    import run_resid_solve as RR

    ry = types.SimpleNamespace(Nl=7)
    ks = types.SimpleNamespace(e_bins=np.arange(6.0))
    D = np.random.default_rng(2).normal(size=(7, 36, 5, 2))
    p = tmp_path / "d.npz"
    np.savez(p, Dc=D)
    assert np.array_equal(RR.load_deficit(str(p), ry, ks), D)
    np.savez(tmp_path / "e.npz", Dc=D[:, :, :4])
    with pytest.raises(SystemExit):
        RR.load_deficit(str(tmp_path / "e.npz"), ry, ks)


def test_residual_carriage_is_exact():
    """L(Δf) equals the vector residual for a linear L (the carriage of the export)."""
    import export_resid_G211d as E

    rng = np.random.default_rng(3)
    L = rng.normal(size=(40, 6 * 5))
    F = rng.normal(size=(25, 6, 5))
    vec = lambda f: L @ f.ravel()                         # noqa: E731
    X = np.stack([vec(f) for f in F])
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    fh = rng.normal(size=(6, 5))
    y = vec(fh)
    for r in (0, 3, 10):
        df, rv = E.residual_f(F, None, U, s, Vt, y, fh, r)
        assert np.max(np.abs(vec(df) - rv)) < 1e-10 * np.abs(y).max()


def test_never_chains_get_zero():
    import export_resid_G211d as E

    D_lines = np.ones((3, 2, 2, 2))
    cw = (np.array([0, 1]), np.array([1, 2]), np.array([0.5, 1.0]),
          np.array([0.5, 0.0]), np.array([False, True]))
    Dc = E.chains_resid(D_lines, cw)
    assert np.all(Dc[0] == 1.0) and np.all(Dc[1] == 0.0)
