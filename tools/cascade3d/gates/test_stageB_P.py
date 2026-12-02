"""Tests of order P (stage B; no solve): G2.11h (the input from two draws, the
evaluation on a synthetic solve, the refusals, the quote), the view of the second
block, and the dry runs of the two drivers.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/test_stageB_P.py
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
import g2_11h as H  # noqa: E402
import test_g2_11e as T  # noqa: E402

S = H.S


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_delta_of_is_the_difference():
    rng = np.random.default_rng(7)
    L = rng.normal(size=(20, 12))
    vec = lambda f: L @ f.ravel()                          # noqa: E731
    F1, F2 = rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 3, 4))
    df, x1, x2, D = H.delta_of(F1, F2, vec)
    v0 = rng.normal(size=20)
    xk = [v0 + vec(F[0]) - vec(F[1]) for F in (F1, F2)]
    assert np.allclose(D, xk[1] - xk[0], atol=1e-12)
    assert np.allclose(vec(df), D, atol=1e-12)
    _df, _a, _b, D0 = H.delta_of(F1, F1.copy(), vec)
    assert np.all(D0 == 0)


def test_quote():
    if not os.path.exists(H.COPY):
        pytest.skip("copy not available")
    t = H.gate_text()
    assert t.startswith("**G2.11h") and "The sequence, fixed now" not in t


def setup_eval(tmp_path, own, other):
    """A synthetic G2.11h solve with the helpers of the G2.11e tests."""
    args = T.setup(tmp_path, {("A", 26): (own, other)})
    root = tmp_path / "root"
    info = json.load(open(root / "inputs" / "inputs.json"))["inputs"]["A_n26"]
    indir = tmp_path / "in"
    os.makedirs(indir)
    info = dict(info, n=0, controls={"x": 0.0})
    json.dump({"inputs": {"A": info}}, open(indir / "inputs.json", "w"))
    os.symlink(root / "A_n26", root / "A")
    e = {"ranks": {"51": {"A": {
        "all_layers": {"max_abs_dKK": 1.25e-3, "n_above_1e-3": 17,
                       "ratio_to_rms": 4.6},
        "own_layer": {"max_abs_dKK": 1.6e-4, "n_above_1e-3": 0,
                      "ratio_to_rms": 0.57},
        "rms_entry": 2.7e-4, "worst_entry": 5.1e-3}}}}
    json.dump(e, open(tmp_path / "e.json", "w"))
    d = dict(zip(args[::2], args[1::2]))
    tp = tmp_path / "copy_t.md"
    tp.write_text("x\n**G2.11h The size of one draw of the tables in the cells (one "
                  "solve; reported, no gate, no rule).** y\n\n**The sequence, fixed "
                  "now.** z\n")
    return ["evaluate", "--root", str(root), "--l1", d["--l1"], "--indir",
            str(indir), "--outdir", str(tmp_path / "out"), "--copy", str(tp),
            "--g211e", str(tmp_path / "e.json")]


def test_evaluate_reported(tmp_path, monkeypatch):
    T.fake_cells(monkeypatch)
    monkeypatch.setattr(H.E, "load_ks", lambda: None)
    args = setup_eval(tmp_path, 3e-3, 1e-3)
    assert H.main(args) == 0
    r = json.load(open(tmp_path / "out" / "G2.11h.json"))
    a = r["A"]
    assert a["all_layers"]["max_abs_dKK"] == pytest.approx(4e-3)
    assert a["own_layer"]["max_abs_dKK"] == pytest.approx(3e-3)
    assert a["all_layers"]["n_above_1e-3"] == 120 and a["sum_of_layers_vs_all"] < 1e-15
    md = open(tmp_path / "out" / "G2.11h.md").read()
    assert md.count("PASS") == 1 and "verdict" not in r and "0.1250%" in md
    assert H.main(args) == 2                                   # written once


def test_inputs_refuse_existing(tmp_path):
    indir = tmp_path / "in"
    os.makedirs(indir)
    (indir / "inputs.json").write_text("{}")
    assert H.main(["inputs", "--indir", str(indir)]) == 2


def test_view_of_the_second_block():
    view = os.path.join(S, "stageB", "b5", "view")
    if not os.path.exists(os.path.join(view, "inputs", "modes.json")):
        pytest.skip("no view")
    import family_b as FB

    m = json.load(open(os.path.join(view, "inputs", "modes.json")))["modes"]
    assert sorted(int(k) for k in m) == list(range(26))
    assert m["0"]["scale"] > 1 and all(m[str(j)]["scale"] == 1.0 for j in range(1, 26))
    for j in range(26):
        assert sha(os.path.join(view, "inputs", f"mode_{j:02d}.npz")) == m[str(j)][
            "sha256"]
    lat = FB.load_lattice(view, 1)
    assert lat[3].shape[-1] == 61                     # enough for n = 26 (and 51)
    b3 = FB.load_lattice(os.path.join(S, "stageB", "b3"), 1)
    assert np.array_equal(lat[3], b3[3])


def fake_inputs(d, labels, key):
    os.makedirs(d, exist_ok=True)
    rec = {}
    for lab in labels:
        p = os.path.join(d, f"{lab}.npz")
        np.savez(p, Dc=np.zeros(2))
        rec[key(lab)] = {"sha256": sha(p)}
    return rec


def test_dry_run_g2_11h(tmp_path):
    ind = tmp_path / "in"
    rec = fake_inputs(str(ind), ["input_A"], lambda lab: "A")
    json.dump({"inputs": rec}, open(ind / "inputs.json", "w"))
    env = dict(os.environ, G211H_ROOT=str(tmp_path / "root"),
               G211H_OUT=str(tmp_path / "out"), G211H_IN=str(ind),
               G211H_B1REPORT=str(tmp_path / "rep.md"))
    cmd = ["zsh", os.path.join(HERE, "run_g2_11h.sh"), "--dry-run", "--cores", "4-7"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "G2.11h waits" in r.stdout and "nothing started" in r.stdout
    (tmp_path / "rep.md").write_text("x")
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "waits" not in r.stdout and "[to run]" in r.stdout
    r = subprocess.run(cmd[:2], capture_output=True, text=True, env=env)
    assert r.returncode == 2
    np.savez(ind / "input_A.npz", Dc=np.ones(2))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 6
    assert not os.path.exists(tmp_path / "root")


def test_dry_run_block_B2(tmp_path):
    ind = tmp_path / "b5in"
    labs = [f"mode_{j:02d}" for j in range(7, 26)]
    rec = fake_inputs(str(ind), labs, lambda lab: str(int(lab[-2:])))
    json.dump({"modes": rec}, open(ind / "modes.json", "w"))
    view = tmp_path / "view" / "inputs"
    os.makedirs(view)
    (view / "modes.json").write_text("{}")
    sol = tmp_path / "solves"
    env = dict(os.environ, STAGEB_SOLVES=str(sol), STAGEB_B5_INPUTS=str(ind),
               STAGEB_B5_VIEW=str(tmp_path / "view"),
               STAGEB_B1_REPORT=str(tmp_path / "rep.md"))
    cmd = ["zsh", os.path.join(HERE, "run_block_B2.sh"), "--dry-run"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("... ok") == 19 and "second block waits" in r.stdout
    assert "0 of 28" in r.stdout and r.stdout.count("[to run]") == 76
    for j in range(7):
        os.makedirs(sol / f"vec_{j:02d}")
        for i in range(1, 5):
            (sol / f"vec_{j:02d}" / f"tangents_b{i}.npz").write_text("x")
    (tmp_path / "rep.md").write_text("x")
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "28 of 28" in r.stdout and "waits" not in r.stdout
    r = subprocess.run(cmd + ["5"], capture_output=True, text=True, env=env)
    assert r.returncode == 2
    np.savez(ind / "mode_11.npz", Dc=np.ones(2))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 6
    assert sorted(os.listdir(sol)) == [f"vec_{j:02d}" for j in range(7)]
