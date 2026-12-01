"""Gate G2.9 (energy grid of the boundary term; stage A): G2.9.md and .json.

Binding texts (quoted verbatim in the result file; the script refuses to run if a
quote is not in its file): ``$N3/c2/solver/stageA/GATES_STAGE_A.md``, "G2.9", and
the variation as fixed on 2026-12-01 (``stageA/GATES_STAGE_A_1c.md``, "G2.9: the
variation, fixed here before the first boundary solve of the gate"): moments about
the content centroid (``boundary.EnergyMoments``), levels 0, 1, 2.

- Level 0: the frozen ``caps_M8/cap10_B``.  Levels 1 and 2: cap solves with
  ``run_solve3d.py run --e-moments 1`` and ``--e-moments 2`` on the state of cap10_B
  (cap of 10 deg, grid B, h_ref = 0, M = 8, the same kernel set, tables and guard),
  combined at M = 8.
- Primal: the boundary with no cutoff is unchanged by construction, so the primal of
  every tangents file of levels 1 and 2 must equal the frozen primal of cap10_B bit
  for bit (``I``, ``F_ground``); the script stops if it does not.
- K = phi_cut / phi_0 in the 4800 cells.  Level n is converged if level n + 1 moves
  no K by more than ``LIMIT`` (0.001, quoted from the gate text).
- Verdict, as the gate's "What follows": level 0 converged -> PASS; level 0 not and
  level 1 converged -> FAIL at level 0, level 1 becomes the setting; neither ->
  FAIL, no setting changed, back to the PI.
- Reported per step: the largest |dK| and its cell, the mean signed dK, the cells
  above 0.001 and above 0.005, the largest |dK| and the mean signed dK per band and
  per row, the largest move against 0.5% of Phi_cut.
- Inputs checked: cost_json of every tangents file (cap 10, spacing 5 x 1.25, M 8,
  kernel set, guard, h_ref 0, no shift, e_moments 0 / 1 / 2, no e_sub), all 17
  orders, the cells recomputed from the tangents equal to the cells file.

Usage::

    $PY tools/cascade3d/gates/g2_9.py --level1 DIR1 --level2 DIR2 [--level0 DIR0]
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
GATES = os.path.join(N3, "c2", "solver", "stageA", "GATES_STAGE_A.md")
FIXED = os.path.join(N3, "c2", "solver", "stageA", "GATES_STAGE_A_1c.md")
OUTDIR = os.path.join(N3, "c2", "solver", "gates", "G2.9")
LEVEL0 = os.path.join(N3, "c2", "solver", "caps_M8", "cap10_B")
#: the limit, and the sentence of the gate text it is quoted from
LIMIT = 0.001
LIMIT_TEXT = ("Level n is converged if level n + 1 moves the K of no cell by more "
              "than\n  0.001.")
LEVELS = (0, 1, 2)
TAGS = ("b1", "b2", "b3", "b4")
KS_SHA = "32b4215d5bf0de6d2b4600d9aaa991566907aee6e211121ace1b3ca735829bd6"


def block(path, start, stop):
    """The text of ``path`` from the line holding ``start`` to before ``stop``."""
    s = open(path).read()
    i = s.index(start)
    j = s.index(stop, i + len(start))
    return s[i:j].rstrip()


def gate_text(path=GATES):
    t = block(path, "**G2.9 Energy grid of the boundary term", "**G2.10")
    if LIMIT_TEXT not in t:
        raise SystemExit("the limit is not quoted from the gate text")
    return t


def fixed_text(path=FIXED):
    return block(path, "**2026-12-01. G2.9: the variation, fixed here",
                 "**The split of the envelope.")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def check_level(d, level, ks_sha=KS_SHA, recompute=True, primal=None):
    """Metadata and primal of a level's solve directory; returns (cells, info,
    primal) with primal = (I, F_ground) of its first file."""
    guard = None
    orders = []
    pr = None
    for t in TAGS:
        p = os.path.join(d, f"tangents_{t}.npz")
        f = np.load(p)
        c = json.loads(str(f["cost_json"]))
        b = c["boundary"]
        if b.get("cap_deg") != 10.0 or list(b.get("spacing_deg")) != [5.0, 1.25]:
            raise SystemExit(f"{p}: not the cap of 10 deg on grid B")
        if (b.get("h_ref_km", 0.0) != 0.0
                or list(b.get("shift_deg", [0, 0])) != [0, 0]):
            raise SystemExit(f"{p}: h_ref or shift")
        if int(b.get("e_moments", 0)) != level or int(b.get("e_sub", 1)) != 1:
            raise SystemExit(f"{p}: e_moments {b.get('e_moments', 0)} / e_sub "
                             f"{b.get('e_sub', 1)}, expected level {level}")
        if c["M"] != 8 or c["ks_sha256"] != ks_sha:
            raise SystemExit(f"{p}: M or kernel set")
        if guard is None:
            guard = c["guard"]
        elif c["guard"] != guard:
            raise SystemExit(f"{p}: guard differs")
        this = (np.asarray(f["I"]), np.asarray(f["F_ground"]))
        ref = primal if primal is not None else pr
        if ref is not None and not (np.array_equal(this[0], ref[0])
                                    and np.array_equal(this[1], ref[1])):
            raise SystemExit(f"{p}: the primal is not the frozen primal bit for "
                             "bit")
        if pr is None:
            pr = this
        orders += [(int(m), str(q)) for m, q in zip(f["orders"], f["parts"])]
    need = {(m, q) for m in range(9) for q in "cs" if not (q == "s" and m == 0)}
    if set(orders) != need or len(orders) != len(need):
        raise SystemExit(f"{d}: orders {sorted(orders)}")
    cp = os.path.join(d, "cells_M8.npz")
    cells = dict(np.load(cp))
    if recompute:
        import assemble3d as A3
        import run_solve3d as RS

        t = RS.load_tangents(d, list(TAGS))
        Iaz = A3.azimuth_table(t["I0"], t["dI"], t["tangents"], M=8)
        pc = A3.azimuth_cells(t["mu0"], Iaz, t["ks"])
        p0 = A3.phi0_cells(t["mu0"], t["I0"], t["ks"])
        if not (np.array_equal(pc, cells["phi_cut"]) and np.array_equal(
                p0, cells["phi_0"])):
            raise SystemExit(f"{cp}: not the cells of its tangents files")
    return cells, {"dir": d, "cells_sha256": sha256(cp), "guard": guard,
                   "level": level}, pr


def compare(c0, c1, bands):
    if not np.array_equal(c0["phi_0"], c1["phi_0"]):
        raise SystemExit("phi_0 differs between levels")
    K0 = c0["phi_cut"] / c0["phi_0"][..., None]
    K1 = c1["phi_cut"] / c1["phi_0"][..., None]
    dK = K1 - K0
    i = np.unravel_index(np.argmax(np.abs(dK)), dK.shape)
    sp = [str(s) for s in c0["species"]]
    return {
        "max_abs_dK": float(np.abs(dK[i])),
        "at": {"species": sp[i[0]], "band": int(i[1]),
               "band_GeV": [float(bands[i[1]]), float(bands[i[1] + 1])],
               "row": int(i[2]), "az_bin": int(i[3]), "K": float(K0[i]),
               "dK": float(dK[i])},
        "converged": bool(np.abs(dK).max() <= LIMIT),
        "mean_signed_dK": float(dK.mean()),
        "n_above_1e-3": int(np.sum(np.abs(dK) > 1e-3)),
        "n_above_5e-3": int(np.sum(np.abs(dK) > 5e-3)),
        "max_over_half_percent_phicut": float(np.max(np.abs(dK) / (0.005 * K0))),
        "max_abs_dK_per_band": np.abs(dK).max(axis=(0, 2, 3)).tolist(),
        "mean_signed_dK_per_band": dK.mean(axis=(0, 2, 3)).tolist(),
        "max_abs_dK_per_row": np.abs(dK).max(axis=(0, 1, 3)).tolist(),
        "mean_signed_dK_per_row": dK.mean(axis=(0, 1, 3)).tolist(),
        "K_range": [float(K0.min()), float(K0.max())]}


def verdict(p10, p21):
    if p10["converged"]:
        return "PASS", "level 0 converged: nothing is changed"
    if p21["converged"]:
        return ("FAIL", "level 0 not converged, level 1 converged: FAILED at level "
                "0; level 1 (--e-moments 1) becomes the setting of the boundary "
                "term (rule 4); G2.1 and G2.2 are re-run as written; the re-run of "
                "G2.3 is not released")
    return "FAIL", "neither level converged: no setting is changed, back to the PI"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level0", default=LEVEL0)
    ap.add_argument("--level1", required=True)
    ap.add_argument("--level2", required=True)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--name", default="G2.9")
    ap.add_argument("--gates", default=GATES)
    ap.add_argument("--fixed", default=FIXED)
    ap.add_argument("--ks-sha", default=KS_SHA)
    ap.add_argument("--no-recompute", action="store_true")
    a = ap.parse_args(argv)
    md, js = (os.path.join(a.outdir, a.name + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; result files are never overwritten")
    text, fixed = gate_text(a.gates), fixed_text(a.fixed)
    cells, info = [], []
    frozen = None
    for d, lev in zip((a.level0, a.level1, a.level2), LEVELS):
        c, i, pr = check_level(d, lev, a.ks_sha, not a.no_recompute, frozen)
        if frozen is None:
            frozen = pr
        cells.append(c)
        info.append(i)
    if len({json.dumps(i["guard"], sort_keys=True) for i in info}) != 1:
        raise SystemExit("the guard differs between the levels")
    bands = cells[0]["e_band_edges_GeV"]
    p10 = compare(cells[0], cells[1], bands)
    p21 = compare(cells[1], cells[2], bands)
    v, what = verdict(p10, p21)
    res = {"gate": "G2.9", "verdict": v, "what_follows": what, "limit": LIMIT,
           "level1_vs_0": p10, "level2_vs_1": p21, "inputs": info,
           "primal": "bit for bit the frozen primal of cap10_B in every file",
           "command": " ".join(sys.argv),
           "script_sha256": sha256(os.path.abspath(__file__))}
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    L = ["# Gate G2.9: energy grid of the boundary term", "", text, "",
         "The variation, as fixed:", "", fixed, "", f"## Result: **{v}**", "", what,
         "", f"Limit {LIMIT:g} (quoted from the gate text). The primal of every "
         "tangents file of levels 1 and 2 equals the frozen primal of cap10_B bit "
         "for bit.", "",
         "| step | max abs dK | at | converged | mean signed dK | cells > 1e-3 / "
         "> 5e-3 | max dK / (0.5% Phi_cut) |", "|---|---|---|---|---|---|---|"]
    for name, p in (("1 vs 0", p10), ("2 vs 1", p21)):
        at = p["at"]
        L.append(f"| {name} | {p['max_abs_dK']:.2e} | {at['species']}, "
                 f"{at['band_GeV'][0]:.3g}-{at['band_GeV'][1]:.3g} GeV, row "
                 f"{at['row']}, az {at['az_bin']}, K {at['K']:.3f} | "
                 f"{p['converged']} | {p['mean_signed_dK']:+.2e} | "
                 f"{p['n_above_1e-3']} / {p['n_above_5e-3']} | "
                 f"{p['max_over_half_percent_phicut']:.2f} |")
    for key, lab in (("band", "band (0.1 to 10 GeV)"),
                     ("row", "row (cos Z 0 to 1)")):
        L += ["", f"Per {lab}: largest |dK| ; mean signed dK", ""]
        for name, p in (("1 vs 0", p10), ("2 vs 1", p21)):
            L.append(f"- {name}: " + ", ".join(
                f"{x:.1e}" for x in p[f"max_abs_dK_per_{key}"]) + " ; " + ", ".join(
                f"{x:+.1e}" for x in p[f"mean_signed_dK_per_{key}"]))
    L += ["", "Inputs:", ""] + [f"- level {i['level']}: `{i['dir']}` cells sha256 "
                                f"{i['cells_sha256']}" for i in info]
    L += ["", "Command:", "", f"    {res['command']}", "",
          f"Script sha256: {res['script_sha256']}", ""]
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0 if v == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
