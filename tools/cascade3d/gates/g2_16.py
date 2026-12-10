"""G2.16, the source input of the tangent solve (code gate; text
``stageA/GATES_STAGE_A_2w.md`` with the entries of ``stageA/GATES_STAGE_A_2z.md``,
quoted verbatim in the result).  One script, all items, one result file
``G2.16.md`` + ``.json`` in ``--outdir``, never overwritten; PASS or FAIL per item
and overall; the command.  The manager runs it once, after the code is committed.

- Item 1: process b1 of vector 0 (``gates/run_resid_solve.py``, the stored command's
  arguments) with the code as changed, on the cores given (``--cores-item1``, the
  stored run's 0-3, 4 threads), into OUTDIR/item1/vec_00; the 16 arrays and the
  primal against ``stageB/solves/vec_00/tangents_b1.npz`` bit for bit; and every
  existing test of ``tools/cascade3d/`` (pytest; the two closed test files are not
  run, the new test files are run in their items) passes.
- Items 2 to 6: ``test_stage2_term.py`` (toy kernel set, small grid).
- Item 7: ``test_g216_item7.run_item7`` (the known answer; its settings fixed in
  ``stageB/pilot/ITEM7_FIXED.md``), with the rule of 2026-12-10 quoted from
  ``stageA/GATES_STAGE_A_3e.md`` (validity with the doubled reference; every cell).
- Item 8: f_g of vector 0, order 0, component east (the vector's own top, node
  fields kept), run twice in two processes: d_F, d_emis and d_F_ground bit for bit.
``--preview --items 2,3,...`` runs a subset into a directory that is not ``gates/``;
the file names then carry "preview".

Usage (the gate)::

    OMP_NUM_THREADS=1 $PY tools/cascade3d/gates/g2_16.py --outdir $S/gates/G2.16
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
CASC = os.path.join(_HERE, "..")
sys.path.insert(0, CASC)
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
GATES = os.path.join(S, "gates")
COPY_W = os.path.join(S, "stageA", "GATES_STAGE_A_2w.md")
COPY_Z = os.path.join(S, "stageA", "GATES_STAGE_A_2z.md")
COPY_7 = os.path.join(S, "stageA", "GATES_STAGE_A_3e.md")
STORED = os.path.join(S, "stageB", "solves", "vec_00", "tangents_b1.npz")
MODE0 = os.path.join(S, "stageB", "b3", "inputs", "mode_00.npz")
CLOSED_TESTS = ("gates/test_g2_3.py", "gates/test_c2_stats.py")
NEW_TESTS = ("test_stage2_term.py", "test_g216_item7.py")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def texts():
    w = open(COPY_W).read()
    i = w.index("**G2.16 The source input of the tangent solve (code gate).**")
    j = w.index("**What the pilot reports", i)
    z = open(COPY_Z).read()
    k = z.index("**G2.16 as it stands from here.**")
    m = z.index("**Order AD**", k)
    e = open(COPY_7).read()
    a = e.index("**Item 7 of G2.16, from here.**")
    b = e.index("**Order AF**", a)
    return w[i:j].rstrip(), z[k:m].rstrip(), e[a:b].rstrip()


def env():
    e = dict(os.environ)
    e["PYTHONPATH"] = os.pathsep.join([CASC, _HERE, e.get("PYTHONPATH", "")])
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    return e


def compare_npz(ref, new):
    a, b = np.load(ref), np.load(new)
    rows = {}
    for k in a.files:
        if k == "cost_json":
            continue
        x, y = a[k], b[k] if k in b.files else None
        rows[k] = bool(y is not None and x.shape == y.shape and np.array_equal(x, y))
    return rows


def item1(out, cores, basetemp):
    d = os.path.join(out, "item1", "vec_00")
    os.makedirs(os.path.dirname(d), exist_ok=True)
    cmd = ["taskset", "-c", cores, "/usr/bin/time", "-v", "-o",
           os.path.join(out, "item1", "b1.time"), sys.executable,
           os.path.join(_HERE, "run_resid_solve.py"), d, "--deficit-file", MODE0,
           "--orders", "0c,1c,1s,2c,2s", "--batch", "5", "--tag", "b1", "--layers"]
    with open(os.path.join(out, "item1", "b1.log"), "w") as lg:
        rc = subprocess.call(cmd, stdout=lg, stderr=subprocess.STDOUT, env=env())
    arrays = compare_npz(STORED, os.path.join(d, "tangents_b1.npz")) if rc == 0 \
        else {}
    test_cmd = [sys.executable, "-m", "pytest", CASC, "-q", "-p",
                "no:cacheprovider", f"--basetemp={basetemp}"] + [
        f"--ignore={os.path.join(CASC, t)}" for t in CLOSED_TESTS + NEW_TESTS]
    with open(os.path.join(out, "item1", "pytest.log"), "w") as lg:
        trc = subprocess.call(test_cmd, stdout=lg, stderr=subprocess.STDOUT,
                              env=env())
    tail = open(os.path.join(out, "item1", "pytest.log")).read().strip().splitlines()
    return {"solve_rc": rc, "arrays_bit_for_bit": arrays,
            "existing_tests_rc": trc, "existing_tests_summary": tail[-1] if tail
            else "", "met": bool(rc == 0 and arrays and all(arrays.values())
                                 and trc == 0)}


def items2to6(out, basetemp):
    cmd = [sys.executable, "-m", "pytest", os.path.join(CASC, "test_stage2_term.py"),
           "-v", "-p", "no:cacheprovider", f"--basetemp={basetemp}"]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env())
    open(os.path.join(out, "items2to6_pytest.log"), "w").write(p.stdout + p.stderr)
    status = {}
    for line in p.stdout.splitlines():
        if "::test_" in line and (" PASSED" in line or " FAILED" in line):
            name = line.split("::")[1].split()[0]
            status[name] = "PASSED" in line
    groups = {"2": ["test_item2_zero_source"], "3": ["test_item3_linear"],
              "4": ["test_item4_layers_add_up"], "5": ["test_item5_closed_case"],
              "6": ["test_item6_source_of_H",
                    "test_item6_uncollided_is_the_parent_field"]}
    return {k: {"tests": {t: status.get(t, False) for t in v},
                "met": all(status.get(t, False) for t in v)}
            for k, v in groups.items()}, status


ITEM8_CODE = r"""
import sys, numpy as np
sys.path[:0] = [{casc!r}, {gates!r}]
import assemble3d as A3, g2_7, solver3d as S3, run_resid_solve as RR
ry, ks, sha = g2_7.build_geometry()
Dc = RR.load_deficit({mode0!r}, ry, ks)
tl = [t for t in A3.order_tangents(Dc, 8, ks) if (t[0], t[1]) == (0, "c")]
ts = S3.TangentSolver(ry, ks, guard=S3.GUARD_PROTOTYPE, store_nodes=True)
o = ts.solve(np.stack([tl[0][2]]), [0])
np.savez({path!r}, d_F=np.asarray(o["d_F"]), d_emis=np.asarray(o["d_emis"]),
         d_F_ground=np.asarray(o["d_F_ground"]))
"""


def item8(out, cores):
    d = os.path.join(out, "item8")
    os.makedirs(d, exist_ok=True)
    files = []
    for run in ("a", "b"):
        path = os.path.join(d, f"fg_vec00_order0_{run}.npz")
        code = ITEM8_CODE.format(casc=CASC, gates=_HERE, mode0=MODE0, path=path)
        cmd = ["taskset", "-c", cores, "/usr/bin/time", "-v", "-o",
               os.path.join(d, f"{run}.time"), sys.executable, "-c", code]
        with open(os.path.join(d, f"{run}.log"), "w") as lg:
            rc = subprocess.call(cmd, stdout=lg, stderr=subprocess.STDOUT, env=env())
        if rc != 0:
            return {"met": False, "rc": rc}
        files.append(path)
    rows = compare_npz(files[0], files[1])
    return {"arrays_bit_for_bit": rows, "met": bool(rows and all(rows.values()))}


def item7(out):
    import test_g216_item7 as I7

    log = open(os.path.join(out, "item7.log"), "w")
    r = I7.run_item7(log=lambda s: (log.write(s + "\n"), log.flush()))
    r["met"] = bool(r["met"])
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--items", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--cores-item1", default="0-3")
    ap.add_argument("--cores-item8", default="0-3")
    a = ap.parse_args(argv)
    want = [x.strip() for x in a.items.split(",")]
    gate_dir = os.path.realpath(a.outdir).startswith(os.path.realpath(GATES))
    if a.preview and gate_dir:
        raise SystemExit("a preview never writes into gates/")
    if not a.preview and want != [str(i) for i in range(1, 9)]:
        raise SystemExit("the gate runs every item; a subset is a preview")
    stem = "G2.16" + ("_preview" if a.preview else "")
    md, js = (os.path.join(a.outdir, stem + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            print(f"{p} exists; never overwritten")
            return 2
    os.makedirs(a.outdir, exist_ok=True)
    t_w, t_z, t_7 = texts()
    t0 = time.time()
    base = os.path.join(a.outdir, "pytest_tmp")
    res = {"gate": "G2.16", "preview": a.preview, "items": {}}
    if "1" in want:
        res["items"]["1"] = item1(a.outdir, a.cores_item1, base + "1")
    if any(x in want for x in "23456"):
        g, _st = items2to6(a.outdir, base + "2")
        for k, v in g.items():
            if k in want:
                res["items"][k] = v
    if "7" in want:
        res["items"]["7"] = item7(a.outdir)
    if "8" in want:
        res["items"]["8"] = item8(a.outdir, a.cores_item8)
    ok = {k: bool(v["met"]) for k, v in res["items"].items()}
    res["ok"] = ok
    if not a.preview:
        res["verdict"] = "PASS" if all(ok.values()) else "FAIL"
    res["wall_s"] = time.time() - t0
    res["command"] = " ".join([os.path.basename(sys.executable)] + sys.argv)
    files = ["gates/g2_16.py", "solver3d.py", "stage2_term.py", "stage2_reading.py",
             "test_stage2_term.py", "test_g216_item7.py"]
    res["sha256"] = {f: sha256(os.path.join(CASC, f)) for f in files}
    L = ["# G2.16: the source input of the tangent solve"
         + (" — preview (no gate, no verdict)" if a.preview else ""), "",
         "Gate text (copy `stageA/GATES_STAGE_A_2w.md`):", "", t_w, "",
         "As it stands (copy `stageA/GATES_STAGE_A_2z.md`; its item 7 is replaced "
         "by the text below):", "", t_z, "",
         "Item 7 from 2026-12-10 (copy `stageA/GATES_STAGE_A_3e.md`; written after "
         "the numbers of the first text's preview were seen):", "", t_7, ""]
    if not a.preview:
        L += [f"## Result: **{res['verdict']}**", ""]
    for k in sorted(res["items"]):
        v = res["items"][k]
        L.append(f"- item {k}: {'met' if v['met'] else 'NOT met'}")
        if k == "7":
            rep_ = v["reported"]
            for f in v["radii"]:
                L.append(f"  - R x{f}: residue / e1 by cell "
                         + ", ".join(f"{x:+.4f}" for x in rep_["residue_over_e1"][f])
                         + "; wrong reading / e1 "
                         + ", ".join(f"{x:+.2f}" for x in rep_["wrong_over_e1"][f])
                         + "; |full - doubled| / |e1| "
                         + ", ".join(f"{x:.4f}" for x in rep_["doubled_over_e1"][f])
                         + "; E0 / (gamma |e1|) "
                         + ", ".join(f"{x:.4f}" for x in rep_["E0_over_gamma_e1"][f])
                         + "; halved (reported) "
                         + ", ".join(f"{x:.4f}" for x in rep_["halved_over_e1"][f]))
            for f, rr in v["radii"].items():
                L.append(f"  - R x{f}: |e1| {rr['e1']:.4e}, residue "
                         f"{rr['residue']:.4e} "
                         f"({rr['residue'] / rr['e1']:.4f} of |e1|), wrong reading "
                         f"{rr['wrong_residue'] / rr['e1']:.3f} of |e1|, E0 "
                         f"{rr['E0']:.3e}, Q {rr['Q']:.3e}")
            L.append(f"  - valid {v['valid']}; (i)-(iii) {v['items']} (the rule of "
                     "2026-12-10, cell by cell); the first text's rule, reported "
                     f"without a verdict: {v['first_text_reported']}")
        elif k == "1":
            L.append(f"  - solve rc {v['solve_rc']}; arrays bit for bit "
                     f"{sum(v['arrays_bit_for_bit'].values())} of "
                     f"{len(v['arrays_bit_for_bit'])}; existing tests: "
                     f"{v['existing_tests_summary']}")
        elif "tests" in v:
            L.append(f"  - {v['tests']}")
        elif "arrays_bit_for_bit" in v:
            L.append(f"  - {v['arrays_bit_for_bit']}")
    L += ["", "Command:", "", f"    {res['command']}", "",
          "sha256: " + ", ".join(f"{k} {v}" for k, v in res["sha256"].items()), ""]
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1, default=float)
    with open(md, "x") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    if a.preview:
        return 0
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
