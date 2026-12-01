"""Control of G2.11d before its solves (stage A, phase 1g; no solve).

``$N3/c2/solver/stageA/PHASE_1G_PLAN.md`` section 3:
1. The frozen cap10_B deficit built through the tables (``run_solve3d.run_boundary``
   with the options of cap10_B) is written to a file; the runner
   (``run_resid_solve.load_deficit``) reads it back bit for bit, and the tangent
   inputs of all 17 orders formed from the file equal those of the table path bit
   for bit.
2. The problem handed to the solver: ``run_solve3d.cmd_run`` (cap10_B's options,
   orders all, batch 5) and ``run_resid_solve.cmd_run`` (the deficit file) are run
   with ``solver3d.TangentSolver`` and ``assemble3d.run_tangents`` replaced by
   recording stubs (nothing is solved, nothing is written by either): the guard,
   the tangents (order, part, input array), the batch and ``top_c`` must be equal.

Writes ``OUT/frozen_deficit.npz`` and ``OUT/control.json``; refuses to overwrite.

Usage::

    taskset -c 5 /usr/bin/time -v -o T $PY gates/control_G211d.py OUT
"""

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import run_resid_solve as RR  # noqa: E402
import run_solve3d as RS  # noqa: E402


class _Stop(Exception):
    pass


def frozen_args(outdir):
    return argparse.Namespace(
        outdir=outdir, xy="0,0", cap=10.0, spacing="5,1.25", sky_dir=RS.SKY_DIR,
        h_ref=0.0, shift="0,0", half_width=10.0, e_sub=1, e_moments=None, M=8,
        orders="all", batch=5, tag="ctl", cache="")


def record(fn, args):
    """Run ``fn(args)`` with the solver stubbed; return what it hands the solver."""
    import assemble3d as A3
    import solver3d as S3

    rec = {}

    class StubTS:
        def __init__(self, rays, ks, guard=None, **kw):
            rec["guard"] = guard.as_dict() if guard is not None else None
            rec["kw"] = dict(kw)

    def stub_run(ts, tangents, batch, log=print, top_c=None):
        rec["tangents"] = [(int(m), str(p), np.asarray(d)) for m, p, d in tangents]
        rec["batch"] = batch
        rec["top_c"] = top_c
        raise _Stop()

    keep = (S3.TangentSolver, A3.run_tangents)
    S3.TangentSolver, A3.run_tangents = StubTS, stub_run
    try:
        fn(args)
    except _Stop:
        pass
    finally:
        S3.TangentSolver, A3.run_tangents = keep
    return rec


def main(argv=None):
    import assemble3d as A3
    import g2_7

    argv = sys.argv[1:] if argv is None else argv
    out = argv[0]
    fz = os.path.join(out, "frozen_deficit.npz")
    js = os.path.join(out, "control.json")
    for p in (fz, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; never overwritten")
    os.makedirs(out, exist_ok=True)
    c0, w0 = RS.cpu(), time.time()
    ry, ks, sha = g2_7.build_geometry()
    Dc_t, used, where = RS.run_boundary(frozen_args(out), ry, ks)
    np.savez(fz, Dc=Dc_t)
    Dc_f = RR.load_deficit(fz, ry, ks)
    res = {"deficit_bit_for_bit": bool(np.array_equal(Dc_t, Dc_f)),
           "n_tables": len(used)}
    t_t = A3.order_tangents(Dc_t, 8, ks)
    t_f = RR.tangents_of(Dc_f, ks, "all")
    res["n_tangents"] = [len(t_t), len(t_f)]
    res["tangent_inputs_bit_for_bit"] = bool(
        len(t_t) == len(t_f) == 17 and all(
            a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])
            for a, b in zip(t_t, t_f)))
    # the problem handed to the solver, through recording stubs
    r_tab = record(RS.cmd_run, frozen_args(os.path.join(out, "stub_tab")))
    a_f = argparse.Namespace(outdir=os.path.join(out, "stub_file"), deficit_file=fz,
                             orders="all", batch=5, tag="ctl")
    r_fil = record(RR.cmd_run, a_f)
    same = (r_tab.get("guard") == r_fil.get("guard")
            and r_tab.get("kw") == r_fil.get("kw")
            and r_tab.get("batch") == r_fil.get("batch")
            and r_tab.get("top_c") is None and r_fil.get("top_c") is None
            and len(r_tab.get("tangents", [])) == 17
            and len(r_fil.get("tangents", [])) == 17
            and all(a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])
                    for a, b in zip(r_tab["tangents"], r_fil["tangents"])))
    res["solver_inputs_bit_for_bit"] = bool(same)
    res["guard"] = r_tab.get("guard")
    res["nothing_written_by_the_stubbed_runs"] = not any(
        os.path.exists(os.path.join(out, d, "tangents_ctl.npz"))
        for d in ("stub_tab", "stub_file"))
    res["pass"] = bool(res["deficit_bit_for_bit"]
                       and res["tangent_inputs_bit_for_bit"]
                       and res["solver_inputs_bit_for_bit"]
                       and res["nothing_written_by_the_stubbed_runs"])
    import boundary as B

    res["frozen_deficit_sha256"] = B._sha256(fz)
    res["cost"] = {"core_s": RS.cpu() - c0, "wall_s": time.time() - w0}
    res["command"] = " ".join(sys.argv)
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
