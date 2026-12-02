"""Checks inside the driver of the first block of stage B (``run_block_B1.sh``).

``stageB/PHASE_B1_PLAN.md``, point 2:
- ``primal FILE``: I and F_ground of a tangents file against
  ``caps_G29/level1/tangents_b1.npz``: bit for bit, or a relative difference of at
  most 1e-11 (reported as rounding, e.g. another number of threads); else exit 1.
- ``layers FILE``: control (i): max |sum of dI_layers - dI| / max |dI| <= 1e-12;
  else exit 1.
- ``cells DIR``: control (ii): ``DIR/cells_M8.npz`` against
  ``caps_G29/level1/cells_M8.npz``: bit for bit, or every cell within 1e-10
  relative; else exit 1.
Every result is appended to ``LOG`` (one json per line).
"""

import json
import os
import sys
import time

import numpy as np

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
L1 = os.path.join(N3, "c2", "solver", "caps_G29", "level1")
TOL_PRIMAL = 1e-11
TOL_LAYERS = 1e-12
TOL_CELLS = 1e-10


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    den = np.where(b != 0, np.abs(b), 1.0)
    return float(np.max(np.abs(a - b) / den))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cmd, path, log = argv[0], argv[1], argv[2]
    rec = {"check": cmd, "path": path, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if cmd == "primal":
        f, r = np.load(path), np.load(os.path.join(L1, "tangents_b1.npz"))
        exact = bool(np.array_equal(f["I"], r["I"])
                     and np.array_equal(f["F_ground"], r["F_ground"]))
        d = max(rel(f["I"], r["I"]), rel(f["F_ground"], r["F_ground"]))
        ok = exact or d <= TOL_PRIMAL
        rec.update({"bit_for_bit": exact, "max_rel": d})
    elif cmd == "layers":
        f = np.load(path)
        dI, L = f["dI"], f["dI_layers"]
        d = float(np.abs(L.sum(axis=0) - dI).max() / np.abs(dI).max())
        ok = d <= TOL_LAYERS
        rec.update({"max_rel_sum_layers": d})
    elif cmd == "cells":
        a = np.load(os.path.join(path, "cells_M8.npz"))
        b = np.load(os.path.join(L1, "cells_M8.npz"))
        exact = bool(np.array_equal(a["phi_cut"], b["phi_cut"])
                     and np.array_equal(a["phi_0"], b["phi_0"]))
        d = max(rel(a["phi_cut"], b["phi_cut"]), rel(a["phi_0"], b["phi_0"]))
        ok = exact or d <= TOL_CELLS
        rec.update({"bit_for_bit": exact, "max_rel": d})
    else:
        raise SystemExit(f"unknown check {cmd}")
    rec["ok"] = bool(ok)
    with open(log, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
