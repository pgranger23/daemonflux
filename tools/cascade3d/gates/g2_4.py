"""Gate G2.4 (homogeneity), part (a): grid A against grid B; writes G2.4a.md / .json.

Gate text: ``GATES.md`` section C2 (G2.4), the entry "G2.4, the two variations"
(2026-11-23) and, replacing its pair (a), section 3 of the entry of 2026-11-24 (all
quoted in the result file).  Part (b) (reference altitude, entry of 2026-11-30):
``main_b`` below, run as ``g2_4.py b ...``; the code of part (a) is unchanged.

- Inputs: the cells of two cap solves made with ``run_solve3d.py combine``: the cap of
  10 deg on grid B (5 deg in x, 1.25 deg in y; the grid of the solves) and on grid A
  (5 deg in x, 2.5 deg in y), both at M = 8, everything else equal (the solves'
  ``cost_json`` is checked: cap, M, guard, kernel set, code of the same commit).
- Cells: Phi_cut of G2.3, four neutrino species x ten bands (0.1 to 10 GeV) x ten
  cos Z rows x twelve azimuth bins of 30 deg (4800 cells).
- Pass: max |Phi_A - Phi_B| / Phi_B <= 0.005 over the 4800 cells (Phi_B, the finer
  grid and the grid of the solves, as the reference of the move).  Reported: the same
  with Phi_A as the denominator, cells above 0.1%, 0.3%, the worst cell per band, the
  cutoff factor range.

Usage::

    $PY tools/cascade3d/gates/g2_4.py a --cells-b CAP10_B.npz --cells-a CAP10_A.npz \
        --solve-b DIR_B --solve-a DIR_A --outdir OUT

Part (b), after the shifted solves and ``shift_cells.py``::

    $PY tools/cascade3d/gates/g2_4.py b --cells-v V_A.npz \
        --cells-a caps_M8/cap10_A/cells_M8.npz --cells-b caps_M8/cap10_B/cells_M8.npz \
        --solve-a caps_M8/cap10_A --outdir OUT

- V_A: h_ref = 15 km with the displaced location (``shift_cells.py``: cap averages
  at fixed shifts interpolated per ground direction).  The script checks the solves
  of V_A against the base A (cap 10, M 8, grid A, same guard and kernels; h_ref 15
  and 0) and recomputes V_A from its solves.
- Pass: max |V_A - A| / A <= 0.005 over the 4800 cells.  Reported: the same with
  V_A as the denominator; cells above 0.1, 0.3, 0.5, 1, 2, 5%; the worst cell per
  band and per cos Z row; the mean move per (band, row) and its first harmonic in
  azimuth; V_A against the frozen ``cap10_B``.

Exit status 0 PASS, 1 FAIL, 2 input error.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
TOL = 0.005
SPECIES = ("nue", "antinue", "numu", "antinumu")

GATE = """\
**G2.4 Homogeneity (gated).** Halving the spacing of the location grid, and moving the
reference altitude at which a line of sight is attached to a location, each move no
cell of Φ_cut of G2.3 (cap of 10°) by more than 0.5%. The two variations (the spacings,
the altitudes) are fixed here as a dated entry once `DESIGN.md` names the location grid
and the reference altitude, before any C2 solve with the cutoff. Fixed on 2026-11-23
("C2, dated entries"), together with two additions: G2.7 (gated) and G2.8 (reported).

**G2.4, the two variations.**
- (a) Spacing of the location grid: 5° (25 nodes on [−10°, 10°]² in azimuthal
  equidistant coordinates about the site) against 2.5° (81 nodes, which contain the 25).

Pass for each, as the gate says: no cell of Φ_cut of G2.3 (cap of 10°, 4800 cells)
moves by more than 0.5%.

**3. G2.4(a): the pair is replaced before its run.** (entry of 2026-11-24)
- Not run: 5° against 2.5° (entry of 2026-11-23). G2.0 triggered on the 5° grid, the
  cap-averaged proton boundaries of the two differ by 1.65% ± 0.12% by number (cap of
  10°), so a failure was foreseen; and no solve uses the 5° grid.
- The pair now: grid A (5° in x, 2.5° in y, 45 nodes) against grid B (85 nodes, which
  contain the 45). Cap of 10°, M = 8, everything else equal.
- Pass, as the gate says: no cell of Φ_cut of G2.3 (4800 cells) moves by more than
  0.5% between A and B."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def solve_meta(d):
    """cost_json of every tangents file of a solve directory."""
    import glob

    out = []
    for f in sorted(glob.glob(os.path.join(d, "tangents_*.npz"))):
        out.append(json.loads(str(np.load(f)["cost_json"])))
    return out


def check_pair(ma, mb):
    """Both solves: the same cap, M, guard and kernel set; grids A and B."""
    def one(ms):
        keys = {(m["boundary"].get("cap_deg"), m["M"], json.dumps(m["guard"]),
                 m["ks_sha256"]) for m in ms}
        sp = {tuple(m["boundary"]["spacing_deg"]) for m in ms}
        return keys, sp
    ka, sa = one(ma)
    kb, sb = one(mb)
    if len(ka) != 1 or ka != kb:
        raise SystemExit(f"the two solves differ in cap, M, guard or kernels: "
                         f"{ka} {kb}")
    if sa != {(5.0, 2.5)} or sb != {(5.0, 1.25)}:
        raise SystemExit(f"grids are not A and B: {sa} {sb}")
    (cap, M, _g, _k), = ka
    if cap != 10.0 or M != 8:
        raise SystemExit(f"cap {cap}, M {M}: the gate asks for 10 deg and M = 8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("a",))
    ap.add_argument("--cells-b", required=True)
    ap.add_argument("--cells-a", required=True)
    ap.add_argument("--solve-b", required=True)
    ap.add_argument("--solve-a", required=True)
    ap.add_argument("--outdir", default=os.path.join(N3, "c2", "solver", "gates",
                                                     "G2.4"))
    ap.add_argument("--name", default="G2.4a")
    a = ap.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    md, js = (os.path.join(a.outdir, a.name + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; result files are never overwritten")
    check_pair(solve_meta(a.solve_a), solve_meta(a.solve_b))
    cb, ca = np.load(a.cells_b), np.load(a.cells_a)
    for k in ("e_band_edges_GeV", "cosz_edges", "azimuth_edges_deg"):
        if not np.array_equal(cb[k], ca[k]):
            raise SystemExit(f"axes differ: {k}")
    if [str(s) for s in cb["species"]] != list(SPECIES):
        raise SystemExit("species order")
    pb, pa = cb["phi_cut"], ca["phi_cut"]
    if pb.shape != (4, 10, 10, 12) or np.any(pb <= 0) or np.any(pa <= 0):
        raise SystemExit("cells: shape or non-positive values")
    rel = np.abs(pa - pb) / pb
    rel_a = np.abs(pa - pb) / pa
    i = np.unravel_index(np.argmax(rel), rel.shape)
    be, ce, ae = cb["e_band_edges_GeV"], cb["cosz_edges"], cb["azimuth_edges_deg"]
    where = (f"{SPECIES[i[0]]}, {be[i[1]]:.3g}-{be[i[1] + 1]:.3g} GeV, cos Z "
             f"{ce[i[2]]:.1f}-{ce[i[2] + 1]:.1f}, azimuth {ae[i[3]]:.0f}-"
             f"{ae[i[3] + 1]:.0f} deg")
    ok = bool(np.all(rel <= TOL))
    K = pb / cb["phi_0"][..., None]
    res = {"gate": "G2.4(a)", "verdict": "PASS" if ok else "FAIL",
           "max_rel_to_B": float(rel.max()), "at": where, "index": [int(x) for x in i],
           "max_rel_to_A": float(rel_a.max()),
           "n_above": {t: int(np.sum(rel > float(t))) for t in ("1e-3", "3e-3",
                                                                  "5e-3")},
           "worst_per_band": [float(x) for x in rel.max(axis=(0, 2, 3))],
           "K_B_range": [float(K.min()), float(K.max())],
           "inputs": {p: sha256(p) for p in (a.cells_b, a.cells_a)},
           "script_sha256": sha256(os.path.abspath(__file__)),
           "command": " ".join(sys.argv)}
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    L = ["# Gate G2.4(a): location grid A against grid B (cap of 10 deg, M = 8)", "",
         GATE, "", f"## Result: **{res['verdict']}**", "",
         f"Largest move |Phi_A - Phi_B| / Phi_B over the 4800 cells: "
         f"**{rel.max():.3e}** (limit {TOL}) at {where}. With Phi_A as the "
         f"denominator: {rel_a.max():.3e}. Cells above 0.1%, 0.3%, 0.5%: "
         f"{res['n_above']['1e-3']}, {res['n_above']['3e-3']}, "
         f"{res['n_above']['5e-3']}.", "",
         "Worst per band (0.1 to 10 GeV, ascending): " + ", ".join(
             f"{x:.1e}" for x in res["worst_per_band"]) + ".", "",
         f"Cutoff factor K = Phi_cut / Phi_0 on grid B: {K.min():.3f} to "
         f"{K.max():.3f}.", "", "Inputs (sha256):", ""]
    L += [f"- `{p}` {h}" for p, h in res["inputs"].items()]
    L += ["", f"Script sha256: {res['script_sha256']}", "", "Command:", "",
          f"    {res['command']}", ""]
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# part (b): reference altitude (entry of 2026-11-30)
# ---------------------------------------------------------------------------
#: GATES.md, the entry "G2.4, the two variations" of 2026-11-23 (quoted)
GATE_B_1123 = """\
**G2.4, the two variations.**
- (a) Spacing of the location grid: 5° (25 nodes on [−10°, 10°]² in azimuthal
  equidistant coordinates about the site) against 2.5° (81 nodes, which contain the 25).
- (b) Reference altitude: h_ref = 0 (a line of sight belongs to the location under its
  ground point) against h_ref = 15 km with the displaced location (the location of a
  ground cell is the point under its line's crossing of 15 km). Evaluated as in
  `DESIGN_C2.md`, 3.4: six shifted cap averages (shift 0, ±4° east, ±4° north, and 4°
  east with 4° north), interpolated quadratically in the shift, from sky tables at
  15 km on a 5° grid over [−15°, 15°]².
- Before the solves of (b), the interpolation error of the six-shift stencil is
  measured on the deficit itself, with no solve, against deficits built directly at the
  displacement of a set of test directions. If it exceeds 0.001 of the no-cutoff
  boundary anywhere, shifts are added first.

Pass for each, as the gate says: no cell of Φ_cut of G2.3 (cap of 10°, 4800 cells)
moves by more than 0.5%."""

#: GATES.md, entry of 2026-11-30, its heading and sections 1 and 2 (quoted)
ENTRY_1130 = """\
### 2026-11-30. G2.4(b) before its run: tables, base, stencil check, order

The PI released G2.4(b) on 2026-11-30, ahead of the two doublings of G2.5(a), which
stay not released. This entry fixes what the text of 2026-11-23 left open and what has
changed since. It is written before any table at 15 km and before any solve of (b).

**1. Grid of the tables at 15 km: 5° in x by 2.5° in y, not 5° by 5°.**
- The text of 2026-11-23 puts the tables at h_ref = 15 km on a 5° grid over
  [−15°, 15°]². Since then G2.0 triggered on the 5° grid (cap-averaged proton
  boundary 1.65% ± 0.12% off by number, carried by the spacing in y), and no solve
  uses that grid. Its base, a cap solve at h_ref = 0 on the 5° grid, does not exist.
- Now: nodes at multiples of 5° in x and of 2.5° in y inside [−15°, 15°]² (grid A of
  2026-11-24, widened: 91 nodes). All 91 are built. 84 of them have a non-zero weight
  in one of the six shifted caps. Same seed 20261123, line nodes, sectors and rungs
  as all tables; h_ref = 15 km. A new directory; no existing table is touched.
- Why not the grid of the solves (1.25° in y): 155 tables for the six caps, about
  14 core-h, against about 8.5 for the 91. The base on grid A exists (`cap10_A`,
  h_ref = 0, M = 8), so the comparison is like for like in the grid, and G2.4(a)
  bounds what the grid adds (A against B: no cell above 0.392%).

**2. The comparison.**
- Variant V_A: h_ref = 15 km with the displaced location, cap of 10°, M = 8, the
  tables of section 1, evaluated as in `DESIGN_C2.md`, 3.4: shifted cap averages
  (shifts 0, ±4° east, ±4° north, (4°, 4°), unless section 3 changes the set),
  interpolated in the shift; each ground direction uses its own displacement inside
  the cell average.
- Base A: `caps_M8/cap10_A/cells_M8.npz` (h_ref = 0, grid A, M = 8; sha256
  5a7fa191…, the file of G2.4(a)).
- **Pass: max |V_A − A| / A ≤ 0.005 over the 4800 cells of Φ_cut of G2.3.**
- Reported: the same with V_A as the denominator; the cells above 0.1%, 0.3%, 0.5%,
  1%, 2%, 5%; the worst cell per band and per cos Z row; the mean move per (band,
  row) and its first harmonic in azimuth (cosine and sine parts); V_A against the
  frozen `cap10_B`.
- Displacement of a ground direction (cos Z = c, arrival azimuth φ, north through
  east): the angle at the Earth's centre α(c) = Z − asin(sin Z · R / (R + h)), with
  Z = acos c, R = 6371 km, h = 15 km (3.93° at c = 0, 2.00° at 0.05, 1.21° at 0.1,
  0.85° at 0.15, 0.51° at 0.25, 0.23° at 0.5), towards φ: d = α (sin φ, cos φ) in the
  map coordinates (x east, y north). It is applied as the flat shift of
  `LocationGrid.cap_weights` (code of the freeze). What this leaves out against the
  displacement on the sphere, in the frame of each cap point, is estimated and
  reported.
- The solves: the frozen settings of `RESULTS_C2.md`; only the sky directory, h_ref
  and the shift are new. The changed code reproduces `cap10_A`: its boundary (or, if
  none is stored, one tangent solved again) and, from the stored tangents, its cells
  bit for bit."""

#: GATES.md, the addition of 2026-11-30 to that entry (band, rotation; quoted)
ADDITION_1130 = """\
**Addition of 2026-11-30, after the checks of section 3 and the decision of the PI,
before any solve.**
- The stencil check failed (results log, 2026-11-30): 8.94e-03 for the six shifts
  against 0.001, and no stencil of up to ten shifts meets the limit. The check
  stays recorded as failed. Its limit is not reworded.
- The PI was given the numbers and three options (six solves as registered; eight;
  stop the cycle) and answered: "Go with option 1". The stencil is the six shifts
  of the gate, (0, 0), (0, ±4), (±4, 0), (4, 4), quadratic in the shift. Section 2
  stands as written: the pass rule, the base, the flat shift, what is reported.
- The band. At the boundary the interpolation error of the six is at most about
  10% of the altitude effect itself (results log: largest entry 7.9%, rms 10.1%,
  nucleon number 7.4%; each the largest over the test directions). The variation
  is therefore reported with a band: V_A(λ) = A + λ (V_A − A) with λ = 0.9, 1 and
  1.1. The verdict of (b) is read at λ = 1. The largest move scales with λ: if it
  lies between 0.00455 and 0.00556, the verdict of (b) is inside the band, and the
  result file and the report to the PI say so.
- The second evaluation of G2.3 (section 4) is read on V at λ = 1, as written.
  Next to it the same script evaluates V(λ) = B + λ (V_A − A) at λ = 0.9 and 1.1.
  If the verdict of part (a) differs inside the band, the manager goes back to the
  PI before calling it.
- The rotation of the local frame. The flat shift does not turn the frame of the
  displaced point (results log: up to 4.1° at cos Z 0, 3.0e-02 per order, 13% of
  the altitude effect at the boundary). The gate's V_A stays the flat one. Next to
  it, reported and not gated, V_A^rot: the same assembly with the field of every
  shifted solve read at the azimuth φ + δ(c, φ) in place of φ.
  - δ is the bearing, at the displaced point, of the great circle that leaves the
    site at the bearing φ and reaches that point after the angle α(c), minus φ
    (bearings from north through east; to first order δ = α tan(latitude) sin φ).
  - δ is taken at the site. Its spread over the points of the cap is left out; what
    that leaves is estimated at the boundary and reported.
  - The sign is tested against the direct construction of the flat-shift estimate
    (`g2_4b_pre.py`). With δ forced to 0 the assembly returns V_A bit for bit.
  - V^rot = B + (V_A^rot − A) goes to the second evaluation of G2.3 next to V and
    is reported. If V and V^rot differ in the verdict of a part, both are reported
    to the PI as such.
- The solves: the six boundaries by the driver `gates/run_caps15_M8.sh` in its
  default order, started by the manager on the code state of the commit that holds
  this addition. Before it the manager built the six boundaries once without a
  solve, by `run_solve3d.run_boundary` with the driver's options: 45, 48, 48, 50,
  50 and 54 tables, weights summing to 1, all values finite.
- Compute: the cycle stands at 10.6 core-h. Six boundaries are projected at 20.9;
  with the evaluations about 32, the ceiling of section 5. What goes beyond goes
  to the PI before it is spent."""

#: the band of the addition: V_A(lambda) = A + lambda (V_A - A)
BAND_LAMBDAS = (0.9, 1.0, 1.1)
BAND_EDGES = (0.00455, 0.00556)    # as written in the addition

SHA_A = "5a7fa191"                 # caps_M8/cap10_A/cells_M8.npz (the base A)
SHA_B = "f653022c"                 # caps_M8/cap10_B/cells_M8.npz (frozen, reported)
THRESH_B = ("1e-3", "3e-3", "5e-3", "1e-2", "2e-2", "5e-2")


def check_b(metas_v, metas_a):
    """The variant: cap 10, M 8, grid A widened to 15 deg, h_ref 15 km; the base A:
    cap 10, M 8, grid A, h_ref 0; the same guard and kernel set."""
    def keys(ms):
        return {(m["boundary"].get("cap_deg"), m["M"], json.dumps(m["guard"]),
                 m["ks_sha256"], tuple(m["boundary"]["spacing_deg"]),
                 tuple(m["boundary"].get("half_width_deg", (10.0, 10.0))),
                 float(m["boundary"].get("h_ref_km", 0.0))) for m in ms}
    kv, ka = keys(metas_v), keys(metas_a)
    if len(kv) != 1 or len(ka) != 1:
        raise SystemExit(f"solves not homogeneous: {kv} {ka}")
    (cv, Mv, gv, sv, spv, hwv, hv), = kv
    (ca, Ma, ga, sa, spa, hwa, ha), = ka
    if (cv, Mv, ca, Ma) != (10.0, 8, 10.0, 8):
        raise SystemExit("cap 10 deg and M = 8 are asked on both sides")
    if (gv, sv) != (ga, sa):
        raise SystemExit("guard or kernel set differ between V_A and A")
    if spv != (5.0, 2.5) or spa != (5.0, 2.5):
        raise SystemExit(f"grids are not A: {spv} {spa}")
    if hv != 15.0 or ha != 0.0 or hwv != (15.0, 15.0) or hwa != (10.0, 10.0):
        raise SystemExit(f"altitudes / half-widths: V {hv} {hwv}, A {ha} {hwa}")


def harmonic1(move, az_edges):
    """Mean over the azimuth bins and the first harmonic of ``move`` (..., n_az):
    ``(mean, a1, b1)`` with ``move ~ mean + a1 cos(phi) + b1 sin(phi)`` at the bin
    centres (discrete Fourier sum; phi north through east)."""
    e = np.asarray(az_edges, float)
    ph = np.radians(0.5 * (e[:-1] + e[1:]))
    n = ph.size
    return (move.mean(-1), (2.0 / n) * np.sum(move * np.cos(ph), -1),
            (2.0 / n) * np.sum(move * np.sin(ph), -1))


def evaluate_b(pv, pa, pb, axes):
    """Numbers of G2.4(b) from the cells V_A (``pv``), A (``pa``) and the frozen
    ``cap10_B`` (``pb``), each (4, 10, 10, 12)."""
    be, ce, ae = axes
    rel = np.abs(pv - pa) / pa
    rel_v = np.abs(pv - pa) / pv

    def where(i):
        return (f"{SPECIES[i[0]]}, {be[i[1]]:.3g}-{be[i[1] + 1]:.3g} GeV, cos Z "
                f"{ce[i[2]]:.1f}-{ce[i[2] + 1]:.1f}, azimuth {ae[i[3]]:.0f}-"
                f"{ae[i[3] + 1]:.0f} deg")

    def worst(r, axis):
        out = []
        for k in range(r.shape[axis]):
            sub = np.take(r, k, axis=axis)
            j = list(np.unravel_index(np.argmax(sub), sub.shape))
            j.insert(axis, k)
            out.append({"value": float(sub.max()), "at": where(tuple(j))})
        return out
    i = np.unravel_index(np.argmax(rel), rel.shape)
    mv = (pv - pa) / pa
    mean, a1, b1 = harmonic1(mv, ae)
    rb = np.abs(pv - pb) / pb
    ib = np.unravel_index(np.argmax(rb), rb.shape)
    return {"max_rel_to_A": float(rel.max()), "at": where(i),
            "index": [int(x) for x in i], "max_rel_to_V": float(rel_v.max()),
            "at_V": where(np.unravel_index(np.argmax(rel_v), rel.shape)),
            "n_above": {t: int(np.sum(rel > float(t))) for t in THRESH_B},
            "worst_per_band": worst(rel, 1), "worst_per_row": worst(rel, 2),
            "mean_move": mean.tolist(), "harmonic1_cos": a1.tolist(),
            "harmonic1_sin": b1.tolist(),
            "V_vs_B": {"max_rel_to_B": float(rb.max()), "at": where(ib),
                       "n_above": {t: int(np.sum(rb > float(t))) for t in THRESH_B}},
            "K_V_range": None}


def band_b(pv, pa):
    """Largest move |V_A(lambda) - A| / A at lambda = 0.9, 1, 1.1, the verdicts there,
    and whether the move at lambda = 1 lies between the edges of the addition."""
    out = {f"{lam:g}": float(np.max(np.abs(lam * (pv - pa)) / pa))
           for lam in BAND_LAMBDAS}
    m1 = out["1"]
    return {"max_move": out,
            "verdict_at": {k: "PASS" if v <= TOL else "FAIL" for k, v in out.items()},
            "edges": list(BAND_EDGES),
            "inside_band": bool(BAND_EDGES[0] <= m1 <= BAND_EDGES[1])}


def rot_vs_flat(pr, pv, axes):
    """V_A^rot against V_A: largest |V^rot - V| / V, where, and the mean and first
    harmonic in azimuth of (V^rot - V) / V per (species, band, row)."""
    be, ce, ae = axes
    rel = np.abs(pr - pv) / pv
    i = np.unravel_index(np.argmax(rel), rel.shape)
    mean, a1, b1 = harmonic1((pr - pv) / pv, ae)
    return {"max_rel_to_V": float(rel.max()),
            "at": (f"{SPECIES[i[0]]}, {be[i[1]]:.3g}-{be[i[1] + 1]:.3g} GeV, cos Z "
                   f"{ce[i[2]]:.1f}-{ce[i[2] + 1]:.1f}, azimuth {ae[i[3]]:.0f}-"
                   f"{ae[i[3] + 1]:.0f} deg"),
            "n_above": {t: int(np.sum(rel > float(t))) for t in THRESH_B},
            "mean_move": mean.tolist(), "harmonic1_cos": a1.tolist(),
            "harmonic1_sin": b1.tolist()}


def _harmonic_table(L, mean, a1, b1, axes):
    be, ce = axes[0], axes[1]
    L += ["| band \\ cos Z | " + " | ".join(
        f"{ce[j]:.1f}-{ce[j + 1]:.1f}" for j in range(10)) + " |", "|---" * 11 + "|"]
    for b in range(10):
        L.append(f"| {be[b]:.3g}-{be[b + 1]:.3g} | " + " | ".join(
            f"{100 * mean[b, j]:+.3f} / {100 * a1[b, j]:+.3f} / "
            f"{100 * b1[b, j]:+.3f}" for j in range(10)) + " |")


def main_b(argv=None):
    import shift_cells as SC

    ap = argparse.ArgumentParser(prog="g2_4.py b")
    ap.add_argument("--cells-v", required=True, help="V_A (shift_cells.py)")
    ap.add_argument("--cells-a", required=True, help="caps_M8/cap10_A/cells_M8.npz")
    ap.add_argument("--cells-b", required=True, help="caps_M8/cap10_B/cells_M8.npz")
    ap.add_argument("--solve-a", required=True, help="caps_M8/cap10_A")
    ap.add_argument("--outdir", default=os.path.join(N3, "c2", "solver", "gates",
                                                     "G2.4"))
    ap.add_argument("--name", default="G2.4b")
    ap.add_argument("--cells-v-rot", default="",
                    help="V_A^rot (shift_cells.py --rotate): reported, not gated")
    ap.add_argument("--no-hash-check", action="store_true",
                    help="tests only: skip the sha256 prefixes of A and B")
    a = ap.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    md, js = (os.path.join(a.outdir, a.name + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; result files are never overwritten")
    hashes = {p: sha256(p) for p in (a.cells_v, a.cells_a, a.cells_b)}
    if a.cells_v_rot:
        hashes[a.cells_v_rot] = sha256(a.cells_v_rot)
    if not a.no_hash_check and (not hashes[a.cells_a].startswith(SHA_A)
                                or not hashes[a.cells_b].startswith(SHA_B)):
        raise SystemExit("cells of A or B are not the files of the freeze")
    cv, ca, cb = np.load(a.cells_v), np.load(a.cells_a), np.load(a.cells_b)
    dirs = [str(d) for d in cv["solve_dirs"]]
    check_b([m for d in dirs for m in solve_meta(d)], solve_meta(a.solve_a))
    shifts = np.asarray(cv["shifts_deg"], float)
    if not np.any(np.all(shifts == 0.0, axis=1)):
        raise SystemExit("the stencil has no shift 0")
    # the cells of V_A again from the solves (the file is what the solves give)
    r = SC.cells(dirs, SC.parse_space(str(cv["space"])), n_q=int(cv["n_q"]))
    if not np.array_equal(r["phi_cut"], cv["phi_cut"]):
        raise SystemExit("V_A is not the assembly of its solves")
    for k in ("e_band_edges_GeV", "cosz_edges", "azimuth_edges_deg"):
        if not (np.array_equal(cv[k], ca[k]) and np.array_equal(cb[k], ca[k])):
            raise SystemExit(f"axes differ: {k}")
    for c in (cv, ca, cb):
        if [str(s) for s in c["species"]] != list(SPECIES):
            raise SystemExit("species order")
    pv, pa, pb = cv["phi_cut"], ca["phi_cut"], cb["phi_cut"]
    if pa.shape != (4, 10, 10, 12) or pv.shape != pa.shape or pb.shape != pa.shape:
        raise SystemExit("cells: shape")
    if np.any(pv <= 0) or np.any(pa <= 0) or np.any(pb <= 0):
        raise SystemExit("cells: non-positive values")
    if not np.array_equal(cv["phi_0"], ca["phi_0"]):
        raise SystemExit("Phi_0 differs between V_A and A")
    if "rotate" in cv.files and bool(cv["rotate"]):
        raise SystemExit("--cells-v is a rotated assembly; the gate's V_A is flat")
    axes = (ca["e_band_edges_GeV"], ca["cosz_edges"], ca["azimuth_edges_deg"])
    res = evaluate_b(pv, pa, pb, axes)
    ok = bool(res["max_rel_to_A"] <= TOL)
    res["band"] = band_b(pv, pa)
    rot = None
    if a.cells_v_rot:
        cr = np.load(a.cells_v_rot)
        if "rotate" not in cr.files or not bool(cr["rotate"]):
            raise SystemExit("--cells-v-rot is not a rotated assembly")
        if [str(d) for d in cr["solve_dirs"]] != dirs or str(cr["space"]) != str(
                cv["space"]):
            raise SystemExit("V_A^rot is not made from the solves of V_A")
        for k in ("e_band_edges_GeV", "cosz_edges", "azimuth_edges_deg", "phi_0"):
            if not np.array_equal(cr[k], ca[k]):
                raise SystemExit(f"V_A^rot: {k} differs from A")
        rr = SC.cells(dirs, SC.parse_space(str(cr["space"])), n_q=int(cr["n_q"]),
                      rotate=True)
        if not np.array_equal(rr["phi_cut"], cr["phi_cut"]):
            raise SystemExit("V_A^rot is not the rotated assembly of its solves")
        pr = cr["phi_cut"]
        if pr.shape != pa.shape or np.any(pr <= 0):
            raise SystemExit("V_A^rot cells: shape or non-positive values")
        rot = evaluate_b(pr, pa, pb, axes)
        rot["band"] = band_b(pr, pa)
        rot["vs_V_A"] = rot_vs_flat(pr, pv, axes)
        rot["delta_max_deg"] = float(cr["delta_max_deg"])
        rot["n_q"] = int(cr["n_q"])
        rot["quad_rel_change_2nq"] = float(cr["quad_rel_change_2nq"])
        rot["note"] = "reported, not gated"
        res["V_A_rot"] = rot
    K = pv / cv["phi_0"][..., None]
    res.update({"gate": "G2.4(b)", "verdict": "PASS" if ok else "FAIL",
                "K_V_range": [float(K.min()), float(K.max())],
                "stencil": {"shifts_deg": shifts.tolist(), "space": str(cv["space"]),
                            "n_q": int(cv["n_q"]),
                            "quad_rel_change_2nq": float(cv["quad_rel_change_2nq"])},
                "solves_V": dirs, "inputs": hashes,
                "script_sha256": sha256(os.path.abspath(__file__)),
                "command": " ".join(sys.argv)})
    res = {k: res[k] for k in ["gate", "verdict"] + [k for k in res
                                                     if k not in ("gate", "verdict")]}
    with open(js, "w") as fh:
        json.dump(res, fh, indent=1)
    ce = axes[1]
    L = ["# Gate G2.4(b): reference altitude h_ref = 15 km against 0 (cap of 10 deg, "
         "grid A, M = 8)", "", "## Gate text", "", GATE, "", GATE_B_1123, "",
         ENTRY_1130, "", ADDITION_1130, "", f"## Result: **{res['verdict']}**",
         "",
         f"Largest move |V_A - A| / A over the 4800 cells: "
         f"**{res['max_rel_to_A']:.3e}** (limit {TOL}) at {res['at']}. With V_A as "
         f"the denominator: {res['max_rel_to_V']:.3e} at {res['at_V']}.", "",
         "Cells above 0.1%, 0.3%, 0.5%, 1%, 2%, 5%: " + ", ".join(
             str(res["n_above"][t]) for t in THRESH_B) + ".", "",
         "Band (addition of 2026-11-30; the verdict is read at lambda = 1): largest "
         "move of V_A(lambda) = A + lambda (V_A - A) at lambda = 0.9, 1, 1.1: "
         + ", ".join(f"{res['band']['max_move'][k]:.3e} ({res['band']['verdict_at'][k]})"
                     for k in ("0.9", "1", "1.1")) + ".", "",
         (f"**The verdict of (b) is inside the band** (largest move between "
          f"{BAND_EDGES[0]} and {BAND_EDGES[1]})." if res["band"]["inside_band"]
          else f"The verdict of (b) is not inside the band (largest move outside "
          f"{BAND_EDGES[0]} to {BAND_EDGES[1]})."), "",
         "Worst cell per band (0.1 to 10 GeV, ascending):", ""]
    L += [f"- {w['value']:.3e} at {w['at']}" for w in res["worst_per_band"]]
    L += ["", "Worst cell per cos Z row (0 to 1, ascending):", ""]
    L += [f"- {w['value']:.3e} at {w['at']}" for w in res["worst_per_row"]]
    mean = np.mean(res["mean_move"], axis=0)
    a1 = np.mean(res["harmonic1_cos"], axis=0)
    b1 = np.mean(res["harmonic1_sin"], axis=0)
    L += ["", "Mean move (V_A - A) / A per (band, row), averaged over the 12 "
          "azimuth bins and the four species, and its first harmonic in azimuth "
          "(cosine / sine parts at the bin centres), in %; per species in the json:",
          "", "| band \\ cos Z | " + " | ".join(
              f"{ce[j]:.1f}-{ce[j + 1]:.1f}" for j in range(10)) + " |",
          "|---" * 11 + "|"]
    be = axes[0]
    for b in range(10):
        L.append(f"| {be[b]:.3g}-{be[b + 1]:.3g} | " + " | ".join(
            f"{100 * mean[b, j]:+.3f} / {100 * a1[b, j]:+.3f} / "
            f"{100 * b1[b, j]:+.3f}" for j in range(10)) + " |")
    vb = res["V_vs_B"]
    L += ["", f"V_A against the frozen `cap10_B` (reported): largest |V_A - B| / B "
          f"{vb['max_rel_to_B']:.3e} at {vb['at']}; cells above 0.1% ... 5%: "
          + ", ".join(str(vb["n_above"][t]) for t in THRESH_B) + ".", "",
          f"Cutoff factor K = Phi_cut / Phi_0 of V_A: {K.min():.3f} to "
          f"{K.max():.3f}.", "",
          f"Stencil: shifts {shifts.tolist()} deg, space {res['stencil']['space']}; "
          f"azimuth quadrature {res['stencil']['n_q']} Gauss-Legendre nodes per bin "
          f"(change to twice as many: {res['stencil']['quad_rel_change_2nq']:.1e}).",
          "", "Solves of V_A:", ""]
    L += [f"- `{d}`" for d in dirs]
    if rot is not None:
        vr = rot["vs_V_A"]
        L += ["", "## V_A^rot (rotation of the local frame; reported, not gated)", "",
              f"Largest move |V_A^rot - A| / A: {rot['max_rel_to_A']:.3e} at "
              f"{rot['at']}; with V_A^rot as the denominator {rot['max_rel_to_V']:.3e}."
              " Cells above 0.1% ... 5%: " + ", ".join(
                  str(rot["n_above"][t]) for t in THRESH_B) + ". At lambda = 0.9, 1, "
              "1.1: " + ", ".join(f"{rot['band']['max_move'][k]:.3e}"
                                  for k in ("0.9", "1", "1.1")) + ".", "",
              "Worst cell per band: " + "; ".join(
                  f"{w['value']:.2e}" for w in rot["worst_per_band"]) + ".", "",
              "Worst cell per cos Z row: " + "; ".join(
                  f"{w['value']:.2e}" for w in rot["worst_per_row"]) + ".", "",
              f"V_A^rot against the frozen `cap10_B`: largest "
              f"{rot['V_vs_B']['max_rel_to_B']:.3e} at {rot['V_vs_B']['at']}.", "",
              f"V_A^rot against V_A: largest |V_A^rot - V_A| / V_A "
              f"{vr['max_rel_to_V']:.3e} at {vr['at']}; cells above 0.1% ... 5%: "
              + ", ".join(str(vr["n_above"][t]) for t in THRESH_B) + ". Largest "
              f"delta {rot['delta_max_deg']:.3f} deg; azimuth rule {rot['n_q']} "
              f"nodes per bin (change to twice as many "
              f"{rot['quad_rel_change_2nq']:.1e}).", "",
              "Mean of (V_A^rot - V_A) / V_A per (band, row) over the azimuth bins "
              "and the species, and its first harmonic (cosine / sine), in %:", ""]
        _harmonic_table(L, np.mean(vr["mean_move"], axis=0),
                        np.mean(vr["harmonic1_cos"], axis=0),
                        np.mean(vr["harmonic1_sin"], axis=0), axes)
        L += ["", "Mean of (V_A^rot - A) / A per (band, row), same layout:", ""]
        _harmonic_table(L, np.mean(rot["mean_move"], axis=0),
                        np.mean(rot["harmonic1_cos"], axis=0),
                        np.mean(rot["harmonic1_sin"], axis=0), axes)
    L += ["", "Inputs (sha256):", ""]
    L += [f"- `{p}` {h}" for p, h in res["inputs"].items()]
    L += ["", f"Script sha256: {res['script_sha256']}", "", "Command:", "",
          f"    {res['command']}", ""]
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L[-40:]))
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "b":
        sys.exit(main_b(sys.argv[2:]))
    sys.exit(main())
