"""Tests of G2.11e's code (stage B; no solve): the choice of the members, the carriage
of a residual, the layer of an altitude, the evaluation and its branches on synthetic
solve directories, the refusals, the dry run of the driver.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/test_g2_11e.py
-q -p no:cacheprovider --basetemp=...``
"""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import g2_11e as G  # noqa: E402
import layers as LY  # noqa: E402

BATCH = (("0c", "1c", "1s", "2c", "2s"), ("3c", "3s", "4c", "4s"),
         ("5c", "5s", "6c", "6s"), ("7c", "7s", "8c", "8s"))
GUARD = {"shape": 0.1, "integral": 0.1, "loss": 0.1, "simpson": None}
CELL = (4, 2, 3, 5)                       # species, bands, rows, azimuth bins
I0, FG = np.zeros(CELL[:3]), np.ones((3, 2))   # phi_0 = 0: ΔK exact
NK = 2 * (len(LY.FINE_KM) - 1)
OWN = 9                                   # coarse [34, 42): fine 18, 19
FINE_OWN, FINE_OTHER = 18, 3


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fake_cells(monkeypatch):
    """Cells linear in the response: I0 + Σ dI, phi_0 = I0 (no kernel set)."""
    monkeypatch.setattr(G, "load_ks", lambda: None)
    monkeypatch.setattr(G, "cells_of",
                        lambda mu0, I, dI, tl, ks: I[..., None] + dI.sum(axis=0))
    monkeypatch.setattr(G, "phi0_of", lambda mu0, I, ks: I.copy())


def write_solve(d, dsha, own, other=0.0, primal=I0, bad_layers=False):
    """Tangents b1..b4: the whole response in tangent 0, split into the own layer
    (branch 0 of fine 18) and another one (fine 3)."""
    os.makedirs(d, exist_ok=True)
    k = 0
    for t, orders in zip(G.TAGS, BATCH):
        n = len(orders)
        dI = np.zeros((n,) + CELL)
        L = np.zeros((NK, n) + CELL)
        if k == 0:
            L[2 * FINE_OWN, 0] = own
            L[2 * FINE_OTHER + 1, 0] = other
            dI[0] = own + other
        if bad_layers and k == 0:
            L *= 1.01
        k += n
        cost = {"boundary": {"deficit_sha256": dsha, "layers": True}, "M": 8,
                "ks_sha256": G.KS_SHA, "guard": GUARD}
        np.savez(os.path.join(d, f"tangents_{t}.npz"), cost_json=json.dumps(cost),
                 orders=np.array([int(o[:-1]) for o in orders]),
                 parts=np.array([o[-1] for o in orders]), I=primal, F_ground=FG,
                 mu0=np.ones(3), dI=dI, dI_layers=L,
                 layer_edges_km=np.asarray(LY.FINE_KM, float))


def setup(tmp_path, resp, bad=None):
    """resp: {(label, n): (own, other)} in units of ΔK/K (phi_cut of level1 = 2)."""
    l1 = tmp_path / "level1"
    os.makedirs(l1)
    np.savez(l1 / "tangents_b1.npz", I=I0, F_ground=FG, cost_json=json.dumps(
        {"M": 8, "ks_sha256": G.KS_SHA, "guard": GUARD}))
    np.savez(l1 / "cells_M8.npz", phi_cut=2.0 * np.ones(CELL), phi_0=I0,
             e_band_edges_GeV=np.array([0.1, 1.0, 10.0]))
    root = tmp_path / "root"
    os.makedirs(root / "inputs")
    rec = {"members": {}, "inputs": {}}
    for n in G.NS:
        for lab in G.LABELS:
            p = root / "inputs" / f"{lab}_n{n}.npz"
            np.savez(p, Dc=np.zeros(3))
            info = {"label": lab, "n": n, "member": [0.05, 150.0, 35.0, "up", 50.0],
                    "h_km": 35.0, "layer": OWN, "worst_entry": 6.8e-3, "rms": 4e-4,
                    "never_weight": 1e-4, "file": str(p), "sha256": sha(p)}
            rec["inputs"][f"{lab}_n{n}"] = info
            own, other = resp.get((lab, n), (1e-5, 0.0))
            write_solve(str(root / f"{lab}_n{n}"),
                        "bad" if bad == ("sha", lab, n) else info["sha256"],
                        2.0 * own, 2.0 * other,
                        I0 + 1e-9 if bad == ("primal", lab, n) else I0,
                        bad == ("layers", lab, n))
    json.dump(rec, open(root / "inputs" / "inputs.json", "w"))
    o = tmp_path / "COPY_o.md"
    o.write_text("x\n**G2.11e. What the truncation of the basis moves in the cells, "
                 "at full scale.** Both members within 0.1% in both measures.\n\n"
                 "**Compute, stage B so far: y**\n")
    p = tmp_path / "COPY_p.md"
    p.write_text("x\n**Fixed before the run (what the text of G2.11e left open).**\n"
                 "- A cell counts as within 0.1% if |ΔK|/K is at most 0.001, "
                 "unrounded.\n\n**While the calibration runs.** z\n")
    return ["--root", str(root), "--l1", str(l1), "--outdir", str(tmp_path / "out"),
            "--copy-o", str(o), "--copy-p", str(p)]


def out(tmp_path, name):
    return json.load(open(tmp_path / "out" / name))


def test_within_at_26(tmp_path, monkeypatch):
    fake_cells(monkeypatch)
    args = setup(tmp_path, {("A", 26): (4e-4, 1e-4), ("B", 26): (-3e-4, 0.0)})
    assert G.main(["evaluate", "--n", "26"] + args) == 0
    r = out(tmp_path, "G2.11e.json")
    assert r["exit_code"] == 0 and "lifted" in r["what_follows"]
    a = r["ranks"]["26"]["A"]
    assert abs(a["all_layers"]["max_abs_dKK"] - 5e-4) < 1e-15
    assert abs(a["own_layer"]["max_abs_dKK"] - 4e-4) < 1e-15
    assert a["max_per_layer"][OWN] == pytest.approx(4e-4)
    assert a["max_per_layer"][LY.coarse_of_fine()[FINE_OTHER]] == pytest.approx(1e-4)
    assert a["all_layers"]["n_above_5e-4"] == 0 and a["sum_of_layers_vs_all"] < 1e-15
    assert a["own_layer"]["ratio_to_rms"] == pytest.approx(1.0)
    assert not os.path.exists(tmp_path / "out" / "interim_n26.json")
    assert G.main(["evaluate", "--n", "26"] + args) == 2       # written once


def test_the_limit_is_unrounded(tmp_path, monkeypatch):
    fake_cells(monkeypatch)
    args = setup(tmp_path / "a", {("A", 26): (1e-3, 0.0), ("B", 26): (1e-3, 0.0)})
    assert G.main(["evaluate", "--n", "26"] + args) == 0       # exactly 0.001
    args = setup(tmp_path / "b", {("A", 26): (1e-3 * (1 + 1e-12), 0.0)})
    assert G.main(["evaluate", "--n", "26"] + args) == 10


def test_own_layer_decides(tmp_path, monkeypatch):
    """The layers cancel at all layers alike; the own layer alone is above."""
    fake_cells(monkeypatch)
    args = setup(tmp_path, {("A", 26): (2e-3, -2e-3)})
    assert G.main(["evaluate", "--n", "26"] + args) == 10
    r = out(tmp_path, "interim_n26.json")
    a = r["ranks"]["26"]["A"]
    assert a["all_layers"]["within"] and not a["own_layer"]["within"]
    assert not os.path.exists(tmp_path / "out" / "G2.11e.json")
    assert "INTERIM" in open(tmp_path / "out" / "interim_n26.md").read()


@pytest.mark.parametrize("b51,code", [(4e-4, 20), (1.5e-3, 30)])
def test_branch_51(tmp_path, monkeypatch, b51, code):
    fake_cells(monkeypatch)
    args = setup(tmp_path, {("A", 26): (2e-3, 0.0), ("B", 26): (1e-4, 0.0),
                            ("A", 51): (5e-4, 0.0), ("B", 51): (b51, 0.0)})
    with pytest.raises(SystemExit, match="interim"):
        G.main(["evaluate", "--n", "51"] + args)                # not before n = 26
    assert G.main(["evaluate", "--n", "26"] + args) == 10
    assert G.main(["evaluate", "--n", "26"] + args) == 2
    assert G.main(["evaluate", "--n", "51"] + args) == code
    r = out(tmp_path, "G2.11e.json")
    assert set(r["ranks"]) == {"26", "51"} and r["exit_code"] == code
    assert r["within"] == {"26": False, "51": code == 20}
    md = open(tmp_path / "out" / "G2.11e.md").read()
    assert "### n = 26" in md and "### n = 51" in md and "Both members within" in md
    assert G.main(["evaluate", "--n", "51"] + args) == 2


@pytest.mark.parametrize("bad,match", [(("sha", "B", 26), "deficit sha256"),
                                       (("primal", "A", 26), "primal"),
                                       (("layers", "A", 26), "control")])
def test_checks_stop(tmp_path, monkeypatch, bad, match):
    fake_cells(monkeypatch)
    args = setup(tmp_path, {("A", 26): (1e-4, 0.0)}, bad=bad)
    with pytest.raises(SystemExit, match=match):
        G.main(["evaluate", "--n", "26"] + args)
    assert not os.path.exists(tmp_path / "out")


def test_input_changed_after_inputs_json(tmp_path, monkeypatch):
    fake_cells(monkeypatch)
    args = setup(tmp_path, {})
    np.savez(tmp_path / "root" / "inputs" / "A_n26.npz", Dc=np.ones(3))
    with pytest.raises(SystemExit, match="inputs.json"):
        G.main(["evaluate", "--n", "26"] + args)


def test_choose():
    R = np.zeros((4, 10))
    R[0, 0] = 5.0                         # largest entry and largest rms: A
    R[1] = 1.0                            # second rms: B
    R[2, :3] = 1.5
    a, b, w, r, order = G.choose(R)
    assert (a, b) == (0, 1) and order[0] == 0
    R[0, 0] = 2.0                         # rms of row 0 now below row 1
    a, b, *_ = G.choose(R)
    assert (a, b) == (0, 1)
    R[3] = 1.2
    a, b, *_ = G.choose(R)
    assert (a, b) == (0, 3)


def test_layer_of_h():
    assert [G.layer_of_h(h) for h in (0, 0.5, 14, 15, 19.99, 35, 50, 80)] == \
        [0, 0, 6, 6, 6, 9, 11, 11]
    assert len(LY.COARSE_KM) - 1 == 12          # 11 up to 50 km and the one above
    with pytest.raises(SystemExit):
        G.layer_of_h(-1)


def test_carriage_is_exact():
    """vec(Δf) = x - P_n x for a linear vec and vectors carried as G2.11e builds them
    (vector 0 = v0/|v0|, the others the POD of the changes with vector 0 removed)."""
    rng = np.random.default_rng(4)
    L = rng.normal(size=(60, 7 * 4))
    vec = lambda f: L @ f.ravel()                         # noqa: E731
    Ftr = rng.normal(size=(30, 7, 4))
    f0, f00, fm = (rng.normal(size=(7, 4)) for _ in range(3))
    v0, x00 = vec(f0), vec(f00)
    n0 = np.linalg.norm(v0)
    e0 = v0 / n0
    dX = np.stack([vec(f) for f in Ftr]) - x00
    cX = dX @ e0
    U, s, Vt = np.linalg.svd(dX - np.outer(cX, e0), full_matrices=False)
    basis = np.vstack([e0, Vt])
    Fr = Ftr - f00 - (cX / n0)[:, None, None] * f0
    fm_ = [f0 / n0] + [np.tensordot(U[:, j] / s[j], Fr, axes=(0, 0))
                       for j in range(12)]
    nus = [1 / n0] + [float((U[:, j] / s[j]) @ (-cX / n0)) for j in range(12)]
    x = v0 + vec(fm) - x00
    for n in (1, 5, 13):
        R, C = G.residual_rows(basis, x[None], n)
        df, nu = G.carry(f0 + fm - f00, 1.0, C[0], np.stack(fm_), np.array(nus))
        assert np.abs(vec(df) - R[0]).max() < 1e-10 * np.abs(x).max()
        assert nu == pytest.approx(1.0 - C[0] @ np.array(nus)[:n])
    w, r = G.residual_curves(basis, x[None], 13)
    assert w[0] == np.abs(x).max() and np.all(np.diff(r) <= 1e-15)


def test_quotes_in_the_copies():
    if not (os.path.exists(G.COPY_O) and os.path.exists(G.COPY_P)):
        pytest.skip("copies not available")
    to, tp = G.gate_texts()
    assert to.startswith("**G2.11e. What the truncation") and "Compute, stage B" \
        not in to and "Reported per solve" in to
    assert tp.startswith("**Fixed before the run") and "While the calibration" \
        not in tp


def test_dry_run(tmp_path):
    ind = tmp_path / "root" / "inputs"
    os.makedirs(ind)
    rec = {"inputs": {}}
    for lab in ("A_n26", "B_n26", "A_n51", "B_n51"):
        p = ind / f"{lab}.npz"
        np.savez(p, Dc=np.zeros(2))
        rec["inputs"][lab] = {"sha256": sha(p)}
    json.dump(rec, open(ind / "inputs.json", "w"))
    env = dict(os.environ, G211E_ROOT=str(tmp_path / "root"),
               G211E_OUT=str(tmp_path / "out"))
    cmd = ["zsh", os.path.join(HERE, "run_g2_11e.sh"), "--dry-run", "--cores", "4-7"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "dry run: nothing started" in r.stdout and r.stdout.count("... ok") == 4
    assert r.stdout.count("[to run]") == 16
    assert sorted(os.listdir(tmp_path / "root")) == ["inputs"]
    os.makedirs(tmp_path / "out")
    json.dump({"exit_code": 30}, open(tmp_path / "out" / "G2.11e.json", "w"))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 30 and "nothing redone" in r.stdout
    np.savez(ind / "B_n51.npz", Dc=np.ones(2))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 6
    r = subprocess.run(cmd[:2], capture_output=True, text=True, env=env)
    assert r.returncode == 2                                     # no --commit
