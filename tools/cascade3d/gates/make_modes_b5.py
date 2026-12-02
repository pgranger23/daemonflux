"""The deficits of the vectors 7 to 25 of the registered basis (the second block of
stage B) and the view read by the block report and G2.12.  ``stageB/PHASE_B3_PLAN.md``.

- ``b5/inputs/mode_JJ.npz`` (J = 7 .. 25) and ``b5/inputs/modes.json``: the code of
  ``family_b.cmd_modes`` for a vector j >= 1 (``family_b.mode_deficit`` of
  ``fmodes[j]``, ``nu[j]`` of ``stageB/b3/basis.npz``; level 1; scale 1).  Control:
  vector 6 recomputed equals ``b3/inputs/mode_06.npz`` bit for bit (not written).
- ``b5/view/``: links to ``b3/basis.npz`` and the lattice parts of step 1,
  ``inputs/mode_JJ.npz`` links for 0 .. 25 and ``inputs/modes.json`` with the entries
  0 .. 6 of ``b3`` and 7 .. 25 of ``b5``: ``b_common`` reads it as its ``b3``.
Nothing is overwritten (the script stops if an output exists).

Usage::

    taskset -c 4-7 $PY tools/cascade3d/gates/make_modes_b5.py
"""

import argparse
import glob
import hashlib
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
B5 = os.path.join(S, "stageB", "b5")
FIRST, LAST = 7, 25


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def deficits(bz, js, W1, b0, cw):
    import family_b as FB

    for j in js:
        yield j, FB.mode_deficit(bz["fmodes"][j], float(bz["nu"][j]), W1, b0, cw)


def make_view(b3, b5, rec5):
    """b5/view: links to the basis and the lattice of b3, the inputs 0 .. 25."""
    view = os.path.join(b5, "view")
    vin = os.path.join(view, "inputs")
    if os.path.exists(view):
        raise SystemExit(f"{view} exists")
    os.makedirs(vin)
    os.symlink(os.path.join(b3, "basis.npz"), os.path.join(view, "basis.npz"))
    for p in sorted(glob.glob(os.path.join(b3, "lattice_step1_part*.npz"))):
        os.symlink(p, os.path.join(view, os.path.basename(p)))
    m3 = json.load(open(os.path.join(b3, "inputs", "modes.json")))
    modes = {}
    for j in range(LAST + 1):
        src = m3["modes"][str(j)] if j < FIRST else rec5["modes"][str(j)]
        modes[str(j)] = dict(src)
        os.symlink(src["file"], os.path.join(vin, f"mode_{j:02d}.npz"))
    rec = {"modes": modes, "basis_sha256": rec5["basis_sha256"],
           "ks_sha256": rec5["ks_sha256"],
           "b3_modes_json_sha256": sha256(os.path.join(b3, "inputs", "modes.json")),
           "b5_modes_json_sha256": sha256(os.path.join(b5, "inputs", "modes.json")),
           "note": "view for b_common: entries 0..6 from b3, 7..25 from b5"}
    with open(os.path.join(vin, "modes.json"), "x") as fh:
        json.dump(rec, fh, indent=1)
    return view


def main(argv=None):
    import boundary as B
    import family_b as FB
    import g2_7

    ap = argparse.ArgumentParser()
    ap.add_argument("--b3", default=B3)
    ap.add_argument("--b5", default=B5)
    a = ap.parse_args(argv)
    outd = os.path.join(a.b5, "inputs")
    js = os.path.join(outd, "modes.json")
    if os.path.exists(js) or os.path.exists(os.path.join(a.b5, "view")):
        raise SystemExit(f"{outd} or the view exists; never overwritten")
    c0 = FB.cpu()
    bpath = os.path.join(a.b3, "basis.npz")
    bz = np.load(bpath)
    if bz["fmodes"].shape[0] <= LAST:
        raise SystemExit("too few vectors carried")
    ry, ks, ks_sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    cw = B.chain_weights(ry, B.line_nodes())
    m3 = json.load(open(os.path.join(a.b3, "inputs", "modes.json")))
    if m3["basis_sha256"] != sha256(bpath) or m3["ks_sha256"] != ks_sha:
        raise SystemExit("b3 inputs were made from another basis or kernel set")
    _j, D6 = next(deficits(bz, [6], W1, b0, cw))
    with np.load(os.path.join(a.b3, "inputs", "mode_06.npz")) as f:
        if not np.array_equal(f["Dc"], D6):
            raise SystemExit("vector 6 recomputed differs from b3/inputs/mode_06.npz")
    os.makedirs(outd, exist_ok=True)
    rec = {"modes": {}, "ks_sha256": ks_sha, "basis_sha256": m3["basis_sha256"],
           "control_mode_06_bit_for_bit": True}
    for j, Dc in deficits(bz, range(FIRST, LAST + 1), W1, b0, cw):
        p = os.path.join(outd, f"mode_{j:02d}.npz")
        if os.path.exists(p):
            raise SystemExit(f"{p} exists")
        np.savez(p, Dc=Dc, vector_index=np.asarray(j), scale=np.asarray(1.0))
        rec["modes"][str(j)] = {"file": p, "sha256": sha256(p), "scale": 1.0,
                                "rel_check_vs_forbidden_shares": None,
                                "max_abs": float(np.abs(Dc).max())}
        print(json.dumps({"j": j, **rec["modes"][str(j)]}), flush=True)
    rec["cpu_s"] = FB.cpu() - c0
    with open(js, "x") as fh:
        json.dump(rec, fh, indent=1)
    view = make_view(a.b3, a.b5, rec)
    for p in glob.glob(os.path.join(outd, "mode_*.npz")) + [js]:
        os.chmod(p, 0o444)
    print(f"{js}: {LAST - FIRST + 1} vectors; view {view}; {FB.cpu() - c0:.0f} core-s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
