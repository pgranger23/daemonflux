"""Tests of the checks and of the dry run of the first block of stage B (no solve).

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/test_block_B1.py
-q -p no:cacheprovider --basetemp=...``
"""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_block_B1 as CB  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def ref(tmp_path):
    d = tmp_path / "level1"
    os.makedirs(d)
    rng = np.random.default_rng(1)
    I, F = rng.uniform(1, 2, (3, 4, 5)), rng.uniform(1, 2, (2, 3))
    np.savez(d / "tangents_b1.npz", I=I, F_ground=F)
    pc, p0 = rng.uniform(1, 2, (4, 10, 10, 12)), rng.uniform(2, 3, (4, 10, 10))
    np.savez(d / "cells_M8.npz", phi_cut=pc, phi_0=p0)
    return str(d), I, F, pc, p0


def test_checks(tmp_path, monkeypatch):
    L1, I, F, pc, p0 = ref(tmp_path)
    monkeypatch.setattr(CB, "L1", L1)
    log = str(tmp_path / "log.jsonl")
    p = tmp_path / "t.npz"
    dI = np.random.default_rng(2).normal(size=(3, 2, 4, 5))
    lay = np.stack([dI * 0.25] * 4)
    np.savez(p, I=I, F_ground=F, dI=dI, dI_layers=lay)
    assert CB.main(["primal", str(p), log]) == 0
    assert CB.main(["layers", str(p), log]) == 0
    np.savez(p, I=I * (1 + 1e-13), F_ground=F, dI=dI, dI_layers=lay)
    assert CB.main(["primal", str(p), log]) == 0          # rounding: accepted
    np.savez(p, I=I * (1 + 1e-9), F_ground=F, dI=dI, dI_layers=lay * 1.01)
    assert CB.main(["primal", str(p), log]) == 1
    assert CB.main(["layers", str(p), log]) == 1
    d = tmp_path / "vec_00"
    os.makedirs(d)
    np.savez(d / "cells_M8.npz", phi_cut=pc, phi_0=p0)
    assert CB.main(["cells", str(d), log]) == 0
    np.savez(d / "cells_M8.npz", phi_cut=pc * (1 + 1e-9), phi_0=p0)
    assert CB.main(["cells", str(d), log]) == 1
    recs = [json.loads(x) for x in open(log)]
    assert recs[0]["bit_for_bit"] is True and recs[2]["bit_for_bit"] is False


def test_dry_run(tmp_path):
    ind = tmp_path / "inputs"
    os.makedirs(ind)
    modes = {}
    for j in range(7):
        p = ind / f"mode_{j:02d}.npz"
        np.savez(p, Dc=np.zeros(2))
        modes[str(j)] = {"sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
    json.dump({"modes": modes}, open(ind / "modes.json", "w"))
    env = dict(os.environ, STAGEB_INPUTS=str(ind),
               STAGEB_SOLVES=str(tmp_path / "solves"))
    r = subprocess.run(["zsh", os.path.join(HERE, "run_block_B1.sh"), "--dry-run",
                        "--cores", "4-7"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "dry run: nothing started" in r.stdout and r.stdout.count("ok") == 7
    assert not os.path.exists(tmp_path / "solves")
    np.savez(ind / "mode_03.npz", Dc=np.ones(2))
    r = subprocess.run(["zsh", os.path.join(HERE, "run_block_B1.sh"), "--dry-run"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 6
