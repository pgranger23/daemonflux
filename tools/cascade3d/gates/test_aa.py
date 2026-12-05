"""Tests of the scripts of order AA (no cells, no solve): G2.14 and G2.12 "in"
(refusals, the assertion on branch 1), the gate form of G2.13(a) / G2.4(c) "in"
(refusals), G2.13(b) "in" (the draw, the 41 vectors, the stored order) and the driver
of its solves (guard required, dry run, input check).

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/test_aa.py -q
-p no:cacheprovider --basetemp=...``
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
import g2_12_in as G12I  # noqa: E402
import g2_13a_in as G13I  # noqa: E402
import g2_13b_in as G13B  # noqa: E402
import g2_14_in as G14I  # noqa: E402
import g2_4c_in as G4I  # noqa: E402

DRIVER = os.path.join(HERE, "run_g2_13b_in.sh")


def test_g214_out_paths(tmp_path):
    md, js = G14I.out_paths("X", True, str(tmp_path))
    assert md.endswith("X_preview.md")
    open(md, "w").close()
    with pytest.raises(SystemExit):
        G14I.out_paths("X", True, str(tmp_path))
    with pytest.raises(SystemExit):
        G14I.out_paths("Y", True, None)
    with pytest.raises(SystemExit):
        G14I.out_paths("Y", True, os.path.join(G14I.GATES, "x"))
    md2, _ = G14I.out_paths("Z", False, None)
    assert md2.startswith(G14I.OUTDIR)


def _tfile(d, i, b1):
    x = np.zeros((46, 2, 3))
    x[1::2] = b1                       # fine layer l, branch 1 at index 2 l + 1
    np.savez(os.path.join(d, f"tangents_b{i}.npz"), dI_layers=x)


def test_branch1_check(tmp_path):
    import assemble_coef as AC

    x = np.arange(46 * 2 * 3, dtype=float).reshape(46, 2, 3)
    b = AC.by_branch(x, "fine")
    assert np.array_equal(b[:, 1], x[1::2])
    for i in range(1, 5):
        _tfile(str(tmp_path), i, 0.0)
    rows = G14I.branch1_check([(0, str(tmp_path), 1.0)])
    assert len(rows) == 4 and all(r[1] == 0.0 for r in rows)
    d2 = tmp_path / "bad"
    d2.mkdir()
    for i in range(1, 5):
        _tfile(str(d2), i, 1e-30 if i == 3 else 0.0)
    rows = G14I.branch1_check([(0, str(d2), 1.0)])
    assert [r[1] != 0.0 for r in rows] == [False, False, True, False]


def test_g212_refusals(tmp_path):
    with pytest.raises(SystemExit):
        G12I.main(["--n", "31", "--preview", "--outdir", str(tmp_path)])
    with pytest.raises(SystemExit):
        G12I.main(["--n", "36", "--preview"])


def test_gate_form_refusals():
    with pytest.raises(SystemExit):
        G13I.main(["--k", "10", "--preview"])
    with pytest.raises(SystemExit):
        G4I.main(["--k", "10", "--preview"])
    assert G13I.OUTDIR.endswith("G2.13a_in") and G4I.OUTDIR.endswith("G2.4c_in")
    assert G4I.H_TOL == 1e-6


def test_g213b_choose():
    rng = np.random.default_rng(1)
    R = rng.normal(size=(228, 7))
    R[100, 3] = 50.0
    im, r1, r2 = G13B.choose(R)
    assert im == 100
    other = [k for k in range(228) if k != 100]
    pick = np.random.default_rng(20261202).choice(227, 2, replace=False)
    assert (r1, r2) == (other[pick[0]], other[pick[1]])


@pytest.mark.skipif(not os.path.isdir(G13B.SB), reason="data absent")
def test_g213b_vectors_and_order():
    V, F, nus, f0, f00, _sha, err = G13B.vectors()
    assert V.shape[0] == 41 and F.shape[0] == 41 and nus.size == 41
    assert err <= 1e-12
    Fh, ho = G13B.held_in()
    assert Fh.shape[0] == 228 and len(ho) == 228


def test_g213b_texts():
    if not os.path.exists(G13B.COPY_RULE):
        pytest.skip("copies absent")
    t13, tp, tr = G13B.texts()
    assert "G2.13" in t13 and "0.1%" in tp and "20261202" in tr


def _run(args, env=None):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run(["zsh", DRIVER] + args, capture_output=True, text=True,
                          env=e)


def test_driver_guard_required_and_dry_run(tmp_path):
    r = _run(["--commit", "HEAD"])
    assert r.returncode == 2 and "--guard" in r.stdout
    root = tmp_path / "root"
    inp = root / "n41" / "inputs"
    inp.mkdir(parents=True)
    rec = {"inputs": {}}
    for lab in ("M", "R1", "R2"):
        p = inp / f"{lab}.npz"
        np.savez(p, Dc=np.zeros(1))
        rec["inputs"][lab] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                              "member": [0, 0, 0, None, 0]}
    (inp / "inputs.json").write_text(json.dumps(rec))
    r = _run(["--dry-run"], {"G213B_IN_ROOT": str(root)})
    assert r.returncode == 0 and "dry run: nothing started" in r.stdout
    rec["inputs"]["R1"]["sha256"] = "0" * 64
    (inp / "inputs.json").write_text(json.dumps(rec))
    r = _run(["--dry-run", "R1"], {"G213B_IN_ROOT": str(root)})
    assert r.returncode == 6
