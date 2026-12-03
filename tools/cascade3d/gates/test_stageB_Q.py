"""Tests of order Q (stage B; no solve): the assembly with a coefficient function
(bit for bit the registered one), the preview outputs (never into gates/, never
overwritten), the interpolation of the move coefficients of G2.4(c1), the choice of
the members of G2.13(b) and its rule on synthetic solves, its driver's dry run, and
the table check of G2.14.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/test_stageB_Q.py
-q -p no:cacheprovider --basetemp=...``
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import b_common as BC  # noqa: E402
import b_preview as P  # noqa: E402
import g2_13b as GB  # noqa: E402
import g2_4c as GC  # noqa: E402
import test_g2_11e as T  # noqa: E402

HAVE7 = all(os.path.exists(os.path.join(BC.SOLVES, f"vec_{j:02d}", "tangents_b4.npz"))
            for j in range(7))


@pytest.mark.skipif(not HAVE7, reason="no first block")
def test_assemble_coef_is_the_registered_assembly():
    import assemble_coef as AC
    import assemble_local as AL

    I0, mu0, sv, lat, ks = BC.inputs(3, 1)
    b1, p1 = AL.iaz_parts(I0, mu0, sv, lat, 3, "coarse", n_q=2)
    b2, p2 = AC.iaz_parts(I0, mu0, sv, 3, "coarse", lat=lat, n_q=2)
    assert np.array_equal(b1, b2) and np.array_equal(p1, p2)
    # the two branches with the same coefficient give the summed response
    u = AC.lattice_coef(lat, list(AL.layer_mids("coarse")))
    _b3, p3 = AC.iaz_parts(I0, mu0, sv, 3, "coarse", branches=(u, u), n_q=2)
    assert np.max(np.abs(p3 - p1)) <= 1e-12 * np.max(np.abs(p1))


def test_preview_paths(tmp_path):
    md, js = P.out_paths("G2.13a", 7, True, str(tmp_path))
    assert md.endswith("G2.13a_n07_preview.md")
    with pytest.raises(SystemExit):
        P.out_paths("G2.13a", 7, True, P.GATES)           # never into gates/
    md2, _ = P.out_paths("X", 7, True)
    assert "/stageB/preview_n07/" in md2
    open(md, "w").write("x")
    with pytest.raises(SystemExit):
        P.out_paths("G2.13a", 7, True, str(tmp_path))     # never overwritten


def test_du_interpolation_is_exact_on_the_grid():
    import family_b as FB

    cs = np.array([0.0, 0.1, 0.3, 1.0])
    phis = np.arange(0.0, 360.0, 60.0)
    hs = np.array([0.0, 5.0, 10.0, 20.0])
    rng = np.random.default_rng(3)
    D = rng.normal(size=(4, 6, 4, 5))
    D[3] = D[3, :1]                                    # c = 1: one value for all phi
    f = GC.du_func((cs, phis, hs, D))
    for ic in (0, 1, 2):
        for ip in (0, 3):
            for ih in (1, 3):
                h = hs[ih]
                s = FB.alpha_of_c(cs[ic], h) / FB.alpha_of_c(0.0, h)
                assert np.allclose(f(h, s, phis[ip]), D[ic, ip, ih], atol=1e-10)
    s = FB.alpha_of_c(0.1, 10.0) / FB.alpha_of_c(0.0, 10.0)
    mid = f(10.0, s, 30.0)
    assert np.allclose(mid, 0.5 * (D[1, 0, 2] + D[1, 1, 2]), atol=1e-10)


def test_training_du_fills_missing_from_nearest_h():
    tr = [(0.0, 0.0, h, None, 0.0) for h in (0.0, 5.0)] + \
         [(0.0, 0.0, 5.0, o, 25.0) for o in GC.DIRS]
    for c in (1.0,):
        tr += [(c, 0.0, h, None, 0.0) for h in (0.0, 5.0)]
        tr += [(c, 0.0, h, o, 25.0) for h in (0.0, 5.0) for o in GC.DIRS]
    tr += [(0.0, 60.0, h, None, 0.0) for h in (0.0, 5.0)]
    tr += [(0.0, 60.0, h, o, 25.0) for h in (0.0, 5.0) for o in GC.DIRS]
    U = np.arange(len(tr), dtype=float)[:, None] * np.ones((1, 3))
    g = GC.training_du(tr, U, 3)
    cs, phis, hs, D = g["E"]
    i5 = tr.index((0.0, 0.0, 5.0, "E", 25.0))
    i0 = tr.index((0.0, 0.0, 5.0, None, 0.0))
    assert np.all(D[0, 0, 0] == U[i5] - U[i0])          # h = 0 missing: from 5 km
    assert np.all(D[0, 0, 1] == U[i5] - U[i0])


def test_g2_13b_choice():
    R = np.zeros((228, 4))
    R[40, 2] = -9.0
    im, r1, r2 = GB.choose(R)
    other = [k for k in range(228) if k != 40]
    pick = np.random.default_rng(20261202).choice(227, 2, replace=False)
    assert im == 40 and (r1, r2) == (other[pick[0]], other[pick[1]])
    assert 40 not in (r1, r2) and r1 != r2


def test_g2_13b_rule_on_synthetic_solves(tmp_path, monkeypatch):
    T.fake_cells(monkeypatch)
    args = T.setup(tmp_path, {("A", 26): (5e-4, 0.0), ("B", 26): (1e-3, 0.0),
                              ("A", 51): (2e-4, 0.0), ("B", 51): (1.2e-3, 0.0)})
    d = dict(zip(args[::2], args[1::2]))
    root = tmp_path / "root"
    src = json.load(open(root / "inputs" / "inputs.json"))["inputs"]
    nd = tmp_path / "g13" / "n26" / "inputs"
    os.makedirs(nd)
    rec = {"inputs": {}}
    for lab, key in zip(GB.LABELS, ("A_n26", "B_n26", "A_n51")):
        rec["inputs"][lab] = dict(src[key], label=lab,
                                  solve_dir=str(root / key))
    json.dump(rec, open(nd / "inputs.json", "w"))
    t = tmp_path / "t.md"
    t.write_text("**G2.13 The lattice of coefficients** x\n**G2.4(c)** y\n")
    tn = tmp_path / "n.md"
    tn.write_text("**Decision 2. The second measure of G2.13(b).** z\n**Decision 3."
                  " w\n")
    a = ["evaluate", "--n", "26", "--root", str(tmp_path / "g13"), "--l1",
         d["--l1"], "--outdir", str(tmp_path / "out"), "--copy", str(t),
         "--copy-n", str(tn)]
    assert GB.main(a) == 0                         # 1e-3 exactly: within
    r = json.load(open(tmp_path / "out" / "G2.13b_n26.json"))
    assert r["verdict"] == "PASS"
    assert GB.main(a) == 2                         # written once
    rec["inputs"]["R2"]["solve_dir"] = str(root / "B_n51")
    rec["inputs"]["R2"].update({k: src["B_n51"][k] for k in ("file", "sha256")})
    os.makedirs(tmp_path / "g13" / "n31" / "inputs")
    json.dump(rec, open(tmp_path / "g13" / "n31" / "inputs" / "inputs.json", "w"))
    a[2] = "31"
    assert GB.main(a) == 1                         # 1.2e-3: fail


def test_g2_13b_dry_run(tmp_path):
    ind = tmp_path / "root" / "n26" / "inputs"
    os.makedirs(ind)
    rec = {"inputs": {}}
    for lab in GB.LABELS:
        p = ind / f"{lab}.npz"
        np.savez(p, Dc=np.zeros(2))
        rec["inputs"][lab] = {"file": str(p), "sha256": P.sha256(str(p)),
                              "solve_dir": str(tmp_path / "root" / "n26" / lab)}
    q = tmp_path / "other.npz"
    np.savez(q, Dc=np.ones(2))
    rec["inputs"]["M"].update(file=str(q), sha256=P.sha256(str(q)),
                              solve_dir=str(tmp_path / "caps_G211e" / "A_n26"))
    json.dump(rec, open(ind / "inputs.json", "w"))
    env = dict(os.environ, G213B_ROOT=str(tmp_path / "root"),
               G213B_OUT=str(tmp_path / "out"))
    cmd = ["zsh", os.path.join(HERE, "run_g2_13b.sh"), "--n", "26", "--dry-run",
           "--cores", "4-7"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "M: reused solve" in r.stdout and r.stdout.count("[to run]") == 8
    assert "dry run: nothing started" in r.stdout
    assert sorted(os.listdir(tmp_path / "root" / "n26")) == ["inputs"]
    r = subprocess.run(cmd[:2] + ["--dry-run"], capture_output=True, text=True,
                       env=env)
    assert r.returncode == 2                       # no --n
    np.savez(ind / "R1.npz", Dc=np.ones(3))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 6


@pytest.mark.skipif(not os.path.exists(os.path.join(BC.B3, "basis.npz")),
                    reason="no basis")
def test_g2_13b_inputs_at_26_reuse_g211e(tmp_path):
    """At n = 26 member M is member A of G2.11e and its input is that of G2.11e."""
    assert GB.main(["inputs", "--n", "26", "--root", str(tmp_path)]) == 0
    rec = json.load(open(tmp_path / "n26" / "inputs" / "inputs.json"))["inputs"]
    assert rec["M"]["member_index"] == 113 and "reused" in rec["M"]
    assert rec["M"]["solve_dir"].endswith("caps_G211e/A_n26")
    assert "reused" not in rec["R1"] and "reused" not in rec["R2"]
    assert GB.main(["inputs", "--n", "26", "--root", str(tmp_path)]) == 2
