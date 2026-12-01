"""Tests of ``gates/g2_9.py`` on synthetic solve directories (no solve).

Run: ``taskset -c 4-7 $PY -m pytest tools/cascade3d/gates/test_g2_9.py -q``
"""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2_9 as G  # noqa: E402

BATCH = (("0c", "1c", "1s", "2c", "2s"), ("3c", "3s", "4c", "4s"),
         ("5c", "5s", "6c", "6s"), ("7c", "7s", "8c", "8s"))
GUARD = {"shape": 0.1, "integral": 0.1, "loss": 0.1, "simpson": None}


def make_dir(d, e_sub, phi_cut, phi_0, spacing=(5.0, 1.25)):
    os.makedirs(d, exist_ok=True)
    for t, orders in zip(G.TAGS, BATCH):
        b = {"cap_deg": 10.0, "spacing_deg": list(spacing)}
        if e_sub != 1:
            b.update({"h_ref_km": 0.0, "shift_deg": [0.0, 0.0], "e_sub": e_sub})
        cost = {"boundary": b, "M": 8, "ks_sha256": G.KS_SHA, "guard": GUARD}
        np.savez(os.path.join(d, f"tangents_{t}.npz"), cost_json=json.dumps(cost),
                 orders=np.array([int(o[:-1]) for o in orders]),
                 parts=np.array([o[-1] for o in orders]))
    np.savez(os.path.join(d, "cells_M8.npz"), phi_cut=phi_cut, phi_0=phi_0,
             species=np.array(["nue", "antinue", "numu", "antinumu"]),
             e_band_edges_GeV=0.1 * 10.0 ** (np.arange(11) / 5.0))


def gates_file(tmp_path):
    p = tmp_path / "GATES.md"
    p.write_text("x\n\n**G2.9 Energy grid of the boundary term (gated).** text\n"
                 "- more\n\n**G2.10 next**\n")
    return str(p)


def levels(tmp_path, dK1, dK2, dphi0=0.0):
    rng = np.random.default_rng(0)
    phi_0 = rng.uniform(1, 2, (4, 10, 10))
    K0 = rng.uniform(0.3, 0.95, (4, 10, 10, 12))
    K1 = K0 + dK1
    K2 = K1 + dK2
    p0b = phi_0 * (1 + dphi0)
    out = []
    for n, (K, p0, e) in enumerate(((K0, phi_0, 1), (K1, p0b, 4), (K2, p0b, 16))):
        d = str(tmp_path / f"L{n}")
        make_dir(d, e, K * p0[..., None], p0)
        out.append(d)
    return out


def run(tmp_path, dirs, name="G2.9", extra=()):
    return G.main(["--level0", dirs[0], "--level1", dirs[1], "--level2", dirs[2],
                   "--outdir", str(tmp_path / "out"), "--name", name, "--gates",
                   gates_file(tmp_path), "--no-recompute", *extra])


def read(tmp_path, name="G2.9"):
    return json.load(open(tmp_path / "out" / f"{name}.json"))


def test_pass(tmp_path):
    dirs = levels(tmp_path, 9e-4, 1e-4)
    assert run(tmp_path, dirs) == 0
    r = read(tmp_path)
    assert r["verdict"] == "PASS" and abs(r["level1_vs_0"]["max_abs_dK"] - 9e-4) < 1e-12


def test_level1_becomes_the_setting(tmp_path):
    dirs = levels(tmp_path, 3e-3, 4e-4, dphi0=0.007)
    assert run(tmp_path, dirs) == 1
    r = read(tmp_path)
    assert r["verdict"] == "FAIL" and "level 1 (--e-sub 4) becomes" in r["what_follows"]
    assert r["level1_vs_0"]["n_phi0_above_half_percent"] == 400
    md = open(tmp_path / "out" / "G2.9.md").read()
    assert "**G2.9 Energy grid of the boundary term (gated).** text\n- more" in md


def test_neither(tmp_path):
    dirs = levels(tmp_path, 3e-3, 1.2e-3)
    assert run(tmp_path, dirs) == 1
    assert "back to the PI" in read(tmp_path)["what_follows"]


def test_refusals(tmp_path):
    dirs = levels(tmp_path, 1e-4, 1e-5)
    assert run(tmp_path, dirs) == 0
    with pytest.raises(SystemExit):
        run(tmp_path, dirs)                          # never overwritten
    with pytest.raises(SystemExit):                  # levels swapped: e_sub
        G.main(["--level0", dirs[0], "--level1", dirs[2], "--level2", dirs[1],
                "--outdir", str(tmp_path / "o2"), "--gates", gates_file(tmp_path),
                "--no-recompute"])
    d = str(tmp_path / "gridA")
    c = np.load(os.path.join(dirs[1], "cells_M8.npz"))
    make_dir(d, 4, c["phi_cut"], c["phi_0"], spacing=(5.0, 2.5))
    with pytest.raises(SystemExit):
        G.main(["--level0", dirs[0], "--level1", d, "--level2", dirs[2],
                "--outdir", str(tmp_path / "o3"), "--gates", gates_file(tmp_path),
                "--no-recompute"])


def test_quote_is_the_file_block():
    if not os.path.exists(G.GATES):
        pytest.skip("gate file not available")
    t = G.gate_text()
    assert t.startswith("**G2.9 Energy grid") and "**G2.10" not in t
    assert "Compute: at most two boundary solves" in t
