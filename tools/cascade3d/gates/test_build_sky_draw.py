"""Tests of the builder of a draw (stage B, phase 2): the seed mapping, the refusals,
the dry run, and the build logic with a stub builder (no table traced).

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/
test_build_sky_draw.py -q -p no:cacheprovider --basetemp=...``
"""

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_sky_draw as D  # noqa: E402
import build_sky_wide as W  # noqa: E402

STUB = '''
import argparse, os, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("cmd"); ap.add_argument("out")
ap.add_argument("--x", type=float); ap.add_argument("--y", type=float)
ap.add_argument("--h-ref"); ap.add_argument("--seed", type=int)
ap.add_argument("--jobs")
a = ap.parse_args()
if os.path.exists(os.path.join(a.out, "FAIL_%g" % a.y)):
    sys.exit(5)
p = os.path.join(a.out, "sky_h0_x%+05.1f_y%+05.1f.npz" % (a.x, a.y))
if os.path.exists(p):
    sys.exit(7)
np.savez(p, seed=np.asarray(a.seed), allowed=np.ones(3, bool),
         cpu_s=np.asarray(1.0))
'''


def stub_code(tmp_path):
    c = tmp_path / "code"
    for sub, txt in (("cascade3d/boundary.py", STUB), ("mc3d/cutoff.py", ""),
                     ("mc3d/primaries.py", "")):
        p = c / "tools" / sub
        os.makedirs(p.parent, exist_ok=True)
        p.write_text(txt)
    return str(c)


def nodes_file(tmp_path, nodes):
    p = tmp_path / "nodes.txt"
    p.write_text("# x,y\n" + "".join(f"{x:g},{y:g}\n" for x, y in nodes))
    return str(p)


def test_seed_mapping():
    assert [D.seed_of(k) for k in (2, 3, 4)] == [20261202, 20261203, 20261204]
    for k in (0, 1, 5):
        with pytest.raises(SystemExit):
            D.seed_of(k)
    assert D.draw_dir(3, "/r") == "/r/d3"


def test_refusals(tmp_path):
    nf = nodes_file(tmp_path, [(0.0, -15.0)])
    root = str(tmp_path / "draws")
    assert D.main([nf, "--draw", "1", "--root", root, "--dry"]) == 2
    assert D.main([nf, "--draw", "2", "--seed", "20261123", "--root", root,
                   "--dry"]) == 2
    assert D.main([nf, "--draw", "2", "--seed", "20261202", "--root", root,
                   "--dry"]) == 0
    for d in (D.SKY, D.SKY_WIDE, os.path.join(D.SKY_WIDE, "x")):
        with pytest.raises(SystemExit):
            D.check_out(d)
    # a root that makes the draw directory sky/ itself
    os.makedirs(tmp_path / "fake", exist_ok=True)
    link = tmp_path / "fake" / "d2"
    os.symlink(D.SKY, link)
    assert D.main([nf, "--draw", "2", "--root", str(tmp_path / "fake"),
                   "--dry"]) == 2
    assert D.main(["--draw", "2", "--root", root]) == 2          # no node file
    assert not os.path.exists(root)


def test_dry_run_writes_nothing(tmp_path, capsys):
    nodes = [(0.0, -15.0), (5.0, 15.0), (-5.0, 0.0)]
    root = str(tmp_path / "draws")
    assert D.main([nodes_file(tmp_path, nodes), "--draw", "2", "--root", root,
                   "--dry"]) == 0
    out = capsys.readouterr().out
    assert "3 to build" in out and "seed 20261202" in out
    i, j = out.index("x5_y15"), out.index("x0_y-15")
    assert i < j                                                # longest first
    est = sum(W.est_min(y) for _x, y in nodes) / 60
    assert f"{est:.2f} core-h" in out
    assert not os.path.exists(root)


def test_build_with_stub(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "LANES", ("4-7", "8-11"))
    code = stub_code(tmp_path)
    root = str(tmp_path / "draws")
    nodes = [(0.0, -15.0), (5.0, -12.5), (-5.0, -15.0)]
    nf = nodes_file(tmp_path, nodes)
    out = D.draw_dir(3, root)
    os.makedirs(out)
    open(os.path.join(out, "FAIL_-12.5"), "w").close()
    rc = D.main([nf, "--draw", "3", "--root", root, "--code", code, "--lanes", "2"])
    assert rc == 1                                              # one failed
    recs = sorted(f for f in os.listdir(out) if f.startswith("build_"))
    r = json.load(open(os.path.join(out, recs[0])))
    assert r["seed"] == 20261203 and len(r["done"]) == 2 and len(r["failed"]) == 1
    assert r["tables_other_seed"] == {}
    os.remove(os.path.join(out, "FAIL_-12.5"))
    import time
    time.sleep(1.1)                                             # a new stamp
    rc = D.main([nf, "--draw", "3", "--root", root, "--code", code, "--lanes", "2"])
    assert rc == 0                                              # restart
    recs = sorted(f for f in os.listdir(out) if f.startswith("build_"))
    assert len(recs) == 2
    r = json.load(open(os.path.join(out, recs[1])))
    assert len(r["skipped_there"]) == 2 and len(r["done"]) == 1
    assert r["missing_at_end"] == []
    assert any(".time." in f for f in os.listdir(os.path.join(out, "logs")))
    assert D.seeds_of_dir(out) == {os.path.basename(W.table_path(out, *n)): 20261203
                                   for n in nodes}
    # a table with another seed in the directory: exit 3
    np.savez(W.table_path(out, 10.0, -15.0), seed=np.asarray(20261123))
    time.sleep(1.1)
    assert D.main([nf, "--draw", "3", "--root", root, "--code", code,
                   "--lanes", "2"]) == 3


def test_budget_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "LANES", ("4-7",))
    code = stub_code(tmp_path)
    root = str(tmp_path / "draws")
    nodes = [(0.0, -15.0), (5.0, -15.0)]
    est = W.est_min(-15.0) / 60
    rc = D.main([nodes_file(tmp_path, nodes), "--draw", "2", "--root", root,
                 "--code", code, "--lanes", "1", "--budget", f"{0.5 * est}"])
    assert rc == 1
    out = D.draw_dir(2, root)
    r = json.load(open([os.path.join(out, f) for f in os.listdir(out)
                        if f.startswith("build_")][0]))
    assert r["done"] == [] and len(r["not_built_budget"]) == 2
