"""Gate G2.11d (calibration in the cells of a truncation of the basis): G2.11d.md/.json.

Binding text: ``$N3/c2/solver/stageA/GATES_STAGE_A_1h.md``, "G2.11d, written before
its run" (quoted verbatim; the script refuses to run without it).  Plan:
``stageA/PHASE_1G_PLAN.md``.

- Inputs: the solves of ``caps_G211d/r21/`` and ``r50/`` (``run_resid_solve.py``,
  tangents b1..b4 and ``cells_M8.npz`` of ``run_solve3d.py combine``), their deficit
  files ``caps_G211d/inputs/resid_r21.npz`` and ``resid_r50.npz``
  (``export_resid_G211d.py``), and the frozen ``caps_M8/cap10_B``.
- Checks: every tangents file names its deficit file and the sha256 of that file;
  M 8, the kernel set and the guard of cap10_B; all 17 orders; every primal (``I``,
  ``F_ground``) bit for bit that of cap10_B; phi_0 equal to cap10_B's; the cells
  recomputed from the tangents equal to the cells file.
- ΔK/K per cell = (phi_cut of the solve − phi_0) / phi_cut of cap10_B: the response
  of the flux to the residual, divided by the frozen Φ_cut.
- Pass: at r = 21 the largest |ΔK/K| over the 4800 cells is at most 0.1%; r = 50 is
  reported against the same limit.  What follows, as fixed in the gate text.

Usage::

    $PY tools/cascade3d/gates/g2_11d.py [--root DIR]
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
COPY = os.path.join(N3, "c2", "solver", "stageA", "GATES_STAGE_A_1h.md")
ROOT = os.path.join(N3, "c2", "solver", "caps_G211d")
FROZEN = os.path.join(N3, "c2", "solver", "caps_M8", "cap10_B")
OUTDIR = os.path.join(N3, "c2", "solver", "gates", "G2.11d")
LIMIT = 0.001
RANKS = (21, 50)
TAGS = ("b1", "b2", "b3", "b4")
RATIOS_ON_RECORD = (0.20, 0.55)
KS_SHA = "32b4215d5bf0de6d2b4600d9aaa991566907aee6e211121ace1b3ca735829bd6"
SPECIES = ("nue", "antinue", "numu", "antinumu")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def gate_text(path=COPY):
    s = open(path).read()
    i = s.index("**2026-12-01. G2.11d, written before its run.")
    j = s.index("**The split of the envelope", i)
    t = s[i:j].rstrip()
    if "at most 0.1%" not in t:
        raise SystemExit("the limit is not in the quoted text")
    return t


def check_solve(d, deficit_file, frozen_primal, guard, ks_sha=KS_SHA,
                recompute=True):
    dsha = sha256(deficit_file)
    orders = []
    for t in TAGS:
        p = os.path.join(d, f"tangents_{t}.npz")
        f = np.load(p)
        c = json.loads(str(f["cost_json"]))
        b = c["boundary"]
        if b.get("deficit_sha256") != dsha:
            raise SystemExit(f"{p}: deficit sha256 differs from {deficit_file}")
        if c["M"] != 8 or c["ks_sha256"] != ks_sha or c["guard"] != guard:
            raise SystemExit(f"{p}: M, kernel set or guard")
        if not (np.array_equal(f["I"], frozen_primal[0])
                and np.array_equal(f["F_ground"], frozen_primal[1])):
            raise SystemExit(f"{p}: the primal is not the frozen primal bit for bit")
        orders += [(int(m), str(q)) for m, q in zip(f["orders"], f["parts"])]
    need = {(m, q) for m in range(9) for q in "cs" if not (q == "s" and m == 0)}
    if set(orders) != need or len(orders) != len(need):
        raise SystemExit(f"{d}: orders {sorted(orders)}")
    cells = dict(np.load(os.path.join(d, "cells_M8.npz")))
    if recompute:
        import assemble3d as A3
        import run_solve3d as RS

        tt = RS.load_tangents(d, list(TAGS))
        Iaz = A3.azimuth_table(tt["I0"], tt["dI"], tt["tangents"], M=8)
        if not (np.array_equal(A3.azimuth_cells(tt["mu0"], Iaz, tt["ks"]),
                               cells["phi_cut"])
                and np.array_equal(A3.phi0_cells(tt["mu0"], tt["I0"], tt["ks"]),
                                   cells["phi_0"])):
            raise SystemExit(f"{d}: cells not those of its tangents")
    return cells, dsha


def evaluate(cells, frozen_cells, max_entry, bands):
    if not np.array_equal(cells["phi_0"], frozen_cells["phi_0"]):
        raise SystemExit("phi_0 differs from cap10_B")
    dKK = (cells["phi_cut"] - cells["phi_0"][..., None]) / frozen_cells["phi_cut"]
    a = np.abs(dKK)
    i = np.unravel_index(np.argmax(a), a.shape)
    mx = float(a[i])
    return {"max_abs_dKK": mx,
            "at": {"species": SPECIES[i[0]], "band": int(i[1]),
                   "band_GeV": [float(bands[i[1]]), float(bands[i[1] + 1])],
                   "row": int(i[2]), "az_bin": int(i[3]), "dKK": float(dKK[i])},
            "n_above_1e-3": int(np.sum(a > 1e-3)),
            "n_above_5e-4": int(np.sum(a > 5e-4)),
            "rms": float(np.sqrt(np.mean(dKK ** 2))),
            "mean_signed": float(dKK.mean()),
            "max_per_species": a.max(axis=(1, 2, 3)).tolist(),
            "max_per_band": a.max(axis=(0, 2, 3)).tolist(),
            "max_per_row": a.max(axis=(0, 1, 3)).tolist(),
            "mean_signed_per_band": dKK.mean(axis=(0, 2, 3)).tolist(),
            "mean_signed_per_row": dKK.mean(axis=(0, 1, 3)).tolist(),
            "max_entry_B0": max_entry,
            "ratio_max_dKK_to_max_entry": mx / max_entry if max_entry > 0 else None,
            "within_limit": bool(mx <= LIMIT)}


def what_follows(e21, e50):
    if e21["within_limit"]:
        return ("PASS", "pass at r = 21: the manager brings the PI a plan of stage B "
                "with the basis fixed in the cells, starting near 21 modes")
    if e50["within_limit"]:
        return ("FAIL", "fail at r = 21 and at most 0.1% at r = 50: to the PI with "
                "both numbers; a plan would start near 50 modes, about 195 core-h of "
                "solves before the tables")
    return ("FAIL", "above 0.1% at both ranks: the manager recommends to stop the "
            "altitude treatment in this form")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--frozen", default=FROZEN)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--copy", default=COPY)
    ap.add_argument("--ks-sha", default=KS_SHA)
    ap.add_argument("--no-recompute", action="store_true")
    a = ap.parse_args(argv)
    md, js = (os.path.join(a.outdir, "G2.11d" + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; result files are never overwritten")
    text = gate_text(a.copy)
    f0 = np.load(os.path.join(a.frozen, "tangents_b1.npz"))
    primal = (np.asarray(f0["I"]), np.asarray(f0["F_ground"]))
    guard = json.loads(str(f0["cost_json"]))["guard"]
    frozen_cells = dict(np.load(os.path.join(a.frozen, "cells_M8.npz")))
    bands = frozen_cells["e_band_edges_GeV"]
    res = {"gate": "G2.11d", "limit": LIMIT, "ranks": {}}
    ev = {}
    for r in RANKS:
        dfile = os.path.join(a.root, "inputs", f"resid_r{r}.npz")
        info = json.loads(str(np.load(dfile)["info_json"]))
        cells, dsha = check_solve(os.path.join(a.root, f"r{r}"), dfile, primal,
                                  guard, a.ks_sha, not a.no_recompute)
        e = evaluate(cells, frozen_cells, float(info["max_entry_B0"]), bands)
        e.update({"member": info["member"], "deficit_file": dfile,
                  "deficit_sha256": dsha,
                  "cells_sha256": sha256(os.path.join(a.root, f"r{r}",
                                                      "cells_M8.npz"))})
        ev[r] = e
        res["ranks"][str(r)] = e
    v, what = what_follows(ev[21], ev[50])
    res.update({"verdict": v, "what_follows": what,
                "ratios_on_record": list(RATIOS_ON_RECORD),
                "primal": "bit for bit the frozen primal of cap10_B in every file",
                "command": " ".join(sys.argv),
                "script_sha256": sha256(os.path.abspath(__file__))})
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    L = ["# Gate G2.11d: what a truncation of the basis moves in the cells", "", text,
         "", f"## Result: **{v}**", "", what, "",
         f"Limit {LIMIT:.1%} of K (largest |ΔK/K| over the 4800 cells at r = 21). "
         "Every primal is the frozen primal of cap10_B bit for bit.", "",
         "| r | member (c, φ, h km, offset, L km) | largest entry of Δ_r (B0) | "
         "largest \\|ΔK/K\\| | cell (species, band, row, az) | cells > 0.1% / > 0.05% "
         "| rms | ratio to the entry (on record 0.20, 0.55) |",
         "|---|---|---|---|---|---|---|---|"]
    for r in RANKS:
        e = ev[r]
        at = e["at"]
        L.append(f"| {r} | {tuple(e['member'])} | {e['max_entry_B0']:.2e} | "
                 f"{e['max_abs_dKK']:.3%} | {at['species']}, {at['band_GeV'][0]:.3g}-"
                 f"{at['band_GeV'][1]:.3g} GeV, row {at['row']}, az {at['az_bin']} | "
                 f"{e['n_above_1e-3']} / {e['n_above_5e-4']} | {e['rms']:.1e} | "
                 f"{e['ratio_max_dKK_to_max_entry']:.3f} |")
    for key, lab in (("species", "species (nue, antinue, numu, antinumu)"),
                     ("band", "band (0.1 to 10 GeV)"), ("row", "row (cos Z 0 to 1)")):
        L += ["", f"Largest |ΔK/K| per {lab}:", ""]
        for r in RANKS:
            L.append(f"- r = {r}: " + ", ".join(f"{x:.2e}"
                                                 for x in ev[r][f"max_per_{key}"]))
    for key in ("band", "row"):
        L += ["", f"Mean signed ΔK/K per {key}:", ""]
        for r in RANKS:
            L.append(f"- r = {r}: " + ", ".join(
                f"{x:+.1e}" for x in ev[r][f"mean_signed_per_{key}"]))
    L += ["", "Inputs:", ""] + [
        f"- r = {r}: `{ev[r]['deficit_file']}` sha256 {ev[r]['deficit_sha256']}; "
        f"cells sha256 {ev[r]['cells_sha256']}" for r in RANKS]
    L += ["", "Command:", "", f"    {res['command']}", "",
          f"Script sha256: {res['script_sha256']}", ""]
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0 if v == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
