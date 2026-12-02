"""The report after a block of stage B (no gate): stop point 2 and the rebuilt
uniform 15 km cells.  ``stageB/PHASE_B1_PLAN.md``.

- The cells with the node-local attachment at n vectors (coarse layers) against the
  uniform cells of ``caps_G29/level1`` (stop point 2: if no cell moves by more than
  0.5%, the treatment is not needed in this form), and against the scheme's own
  uniform attachment at h = 0.
- The uniform attachment at 15 km rebuilt from the modes and the lattice against
  ``caps15_M8/V_A_rot`` (level 0, grid A, the direct shifted solves of G2.4(b)):
  the cells, and the move against h = 0 (rebuilt against the scheme at h = 0,
  V_A_rot against ``caps_M8/cap10_A``).

Writes ``stageB/block_n<NN>/report.md`` / ``.json``, never overwritten.

Usage::

    $PY tools/cascade3d/gates/b_block_report.py --n 7
"""

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

import b_common as BC  # noqa: E402


def main(argv=None):
    import assemble_local as AL

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--solves", default=BC.SOLVES)
    ap.add_argument("--b3", default=BC.B3)
    a = ap.parse_args(argv)
    out = os.path.join(BC.S, "stageB", f"block_n{a.n:02d}")
    md, js = (os.path.join(out, "report" + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists")
    I0, mu0, sv, lat, ks = BC.inputs(a.n, 1, a.solves, a.b3)
    local = AL.cells(I0, mu0, sv, lat, ks, a.n, "coarse")
    uni0 = AL.cells(I0, mu0, sv, lat, ks, a.n, "coarse", uniform_h=0.0)
    uni15 = AL.cells(I0, mu0, sv, lat, ks, a.n, "coarse", uniform_h=15.0)
    lv1 = np.load(BC.LEVEL1)["phi_cut"]
    va = np.load(os.path.join(BC.S, "caps15_M8", "V_A_rot", "cells_M8.npz"))
    ca = np.load(os.path.join(BC.S, "caps_M8", "cap10_A", "cells_M8.npz"))
    m_l1, at_l1, r_l1 = BC.rel_move(local, lv1)
    m_u0, at_u0, r_u0 = BC.rel_move(local, uni0)
    m_s0, _a, _r = BC.rel_move(uni0, lv1)
    mv_re = uni15 / uni0 - 1
    mv_va = va["phi_cut"] / ca["phi_cut"] - 1
    d = np.abs(mv_re - mv_va)
    i = np.unravel_index(np.argmax(d), d.shape)
    res = {"n": a.n,
           "local_vs_caps_G29_level1": {"max": m_l1, "at": at_l1,
                                        "n_above_0p5pct": int(np.sum(r_l1 > 0.005)),
                                        **BC.pattern(r_l1)},
           "local_vs_scheme_uniform_h0": {"max": m_u0, "at": at_u0,
                                          "n_above_0p5pct": int(np.sum(r_u0 > 0.005))},
           "scheme_uniform_h0_vs_caps_G29_level1": m_s0,
           "stop_point_2": ("no cell moves by more than 0.5% against caps_G29/level1:"
                            " the treatment is not needed in this form: stop, to "
                            "the PI" if np.sum(r_l1 > 0.005) == 0 else
                            "cells move by more than 0.5%: the next block may start"),
           "uniform15": {"move_rebuilt_max": float(np.abs(mv_re).max()),
                         "move_V_A_rot_max": float(np.abs(mv_va).max()),
                         "move_difference_max": float(d[i]),
                         "at": [int(x) for x in i],
                         "corr_moves": float(np.corrcoef(mv_re.ravel(),
                                                         mv_va.ravel())[0, 1])},
           "command": " ".join(sys.argv)}
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "cells.npz"), local=local, uniform0=uni0,
             uniform15=uni15)
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    u = res["uniform15"]
    L = [f"# Stage B, report after the block n = {a.n} (no gate)", "",
         f"Node-local cells against caps_G29/level1: largest |Δ|/Φ {m_l1:.3%} at "
         f"{at_l1}; cells above 0.5%: "
         f"{res['local_vs_caps_G29_level1']['n_above_0p5pct']}.", "", f"Stop point 2: {res['stop_point_2']}.", "",
         f"Node-local against the scheme's own uniform attachment at h = 0: "
         f"{m_u0:.3%}; that uniform attachment against caps_G29/level1: {m_s0:.3%}.",
         "", f"Uniform 15 km rebuilt: largest move against h = 0 "
         f"{u['move_rebuilt_max']:.2%} (V_A_rot against cap10_A "
         f"{u['move_V_A_rot_max']:.2%}); largest difference of the moves "
         f"{u['move_difference_max']:.2%} at {u['at']}; correlation "
         f"{u['corr_moves']:.3f}.", "", "Command:", "", f"    {res['command']}", ""]
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
