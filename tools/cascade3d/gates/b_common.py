"""Shared inputs of the stage-B gate scripts (``g2_12.py``, ``b_block_report.py``).

The solved vectors are ``$N3/c2/solver/stageB/solves/vec_JJ/`` (tangents b1..b4 with
``dI_layers``), their scales in ``stageB/b3/inputs/modes.json``, the lattice of
step 1 or 2 in ``stageB/b3/`` (``family_b.load_lattice``).
"""

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
B3 = os.path.join(S, "stageB", "b3")
SOLVES = os.path.join(S, "stageB", "solves")
LEVEL1 = os.path.join(S, "caps_G29", "level1", "cells_M8.npz")


def solved(n, solves=SOLVES, b3=B3):
    """(vector index, directory, scale) of vectors 0 .. n - 1; refuses a gap."""
    modes = json.load(open(os.path.join(b3, "inputs", "modes.json")))["modes"]
    out = []
    for j in range(n):
        d = os.path.join(solves, f"vec_{j:02d}")
        if not all(os.path.exists(os.path.join(d, f"tangents_b{i}.npz"))
                   for i in range(1, 5)):
            raise SystemExit(f"vector {j} is not solved ({d})")
        out.append((j, d, float(modes[str(j)]["scale"])))
    return out


def inputs(n, step=1, solves=SOLVES, b3=B3, base="setting"):
    import assemble_local as AL
    import family_b as FB
    import kernelset as K
    import g2_7

    I0, mu0, sv = AL.load_solves(solved(n, solves, b3))
    lat = FB.load_lattice(b3, step, base)
    ks = K.KernelSet.load(g2_7.KS_PATH)
    return I0, mu0, sv, lat, ks


def rel_move(a, b):
    """|a/b - 1| over the cells, and where its largest value lies."""
    r = np.abs(a / b - 1)
    i = np.unravel_index(np.argmax(r), r.shape)
    return float(r[i]), [int(x) for x in i], r


def pattern(r):
    return {"max_per_band": r.max(axis=(0, 2, 3)).tolist(),
            "max_per_row": r.max(axis=(0, 1, 3)).tolist(),
            "max_per_species": r.max(axis=(1, 2, 3)).tolist()}
