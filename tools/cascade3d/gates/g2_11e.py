"""G2.11e: what the truncation of the basis of the setting moves in the cells, at
full scale (a calibration with a rule; stage B).

Binding text: the G2.11e block of ``$N3/c2/solver/stageA/GATES_STAGE_A_1o.md`` and the
block "Fixed before the run" of ``GATES_STAGE_A_1p.md`` (both quoted verbatim; the
script refuses to run without them).  Plan: ``stageB/PHASE_B1_PLAN.md``, amendment 2.

``inputs`` (no solve; run once): from ``stageB/b3/basis.npz`` (the basis of the
setting, decision 3) and the family parts of ``stageB/b3``:
- the held-out members in the setting, x = v_0 + m - m(0, 0), in the registered
  measure at level 1; Δ_n = x - P_n x, P_n the projection on the vectors 0 .. n - 1;
- the residual of the setting against n (worst entry and rms over all entries of all
  held-out members);
- member A: the largest absolute entry of Δ_26; member B: the largest rms over all
  entries of Δ_26, the second largest if that is A; both kept at n = 51;
- the four inputs ``ROOT/inputs/{A,B}_n{26,51}.npz``: Δ_n carried to forbidden
  shares, Δf = (f_0 + f_m - f_00) - Σ_{j<n} c_j Φ_j with never weight
  1 - Σ_{j<n} c_j ν_j; the vector of Δf must equal Δ_n (``CARRY_TOL``); the deficit
  on the chains by ``family_b.mode_deficit`` (level 1, linear, no clip, never-chains
  ν b0): Δ_n enters with its sign, in the units of the deficit;
- ``ROOT/inputs/inputs.json``: the sha256 of each input, its member, worst entry and
  rms of Δ_n, the residual curves.

``evaluate --n 26|51`` (after the solves ``ROOT/{A,B}_n{n}/``, tangents b1..b4 of
``run_resid_solve.py --layers``):
- checks per file: the deficit sha256 against ``inputs.json`` and the file; layers
  present with the stored edges; M, the kernel set and the guard of
  ``caps_G29/level1``; the primal against ``caps_G29/level1`` (bit for bit, or at
  most 1e-11 relative); control (i) (sum of the layers against dI, 1e-12); all 17
  orders; the cells recomputed equal to ``cells_M8.npz`` when present;
- measure 1 (all layers alike): ΔK/K = (phi_cut - phi_0) / phi_cut of
  ``caps_G29/level1``; measure 2: the same from the response of the coarse layer
  that holds the member's altitude alone (both branches); the largest |ΔK|/K of
  each coarse layer of the scheme (``layers.COARSE_KM``: 11 layers from 0 to 50 km
  and the one above, 12 in all; the "13 layers" of ``_1p`` are these, see
  amendment 2);
- within 0.1%: every cell has |ΔK|/K <= 0.001, unrounded.
- n = 26: both members within in both measures -> the result file
  ``OUTDIR/G2.11e.md``/``.json`` (exit 0); otherwise the interim file
  ``OUTDIR/interim_n26.md``/``.json`` (exit 10).  n = 51 (needs the interim file,
  re-evaluates n = 26 and compares): the result file with both ranks, exit 20 if
  both within in both measures, else 30.  Nothing is overwritten (exit 2).

Usage::

    taskset -c 4-7 $PY gates/g2_11e.py inputs
    taskset -c 0-3 $PY gates/g2_11e.py evaluate --n 26
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
COPY_O = os.path.join(S, "stageA", "GATES_STAGE_A_1o.md")
COPY_P = os.path.join(S, "stageA", "GATES_STAGE_A_1p.md")
B3 = os.path.join(S, "stageB", "b3")
ROOT = os.path.join(S, "caps_G211e")
L1 = os.path.join(S, "caps_G29", "level1")
OUTDIR = os.path.join(S, "gates", "G2.11e")
LIMIT = 1e-3
HALF = 5e-4
NS = (26, 51)
N_CHOOSE = 26
N_TABLE = (0, 1, 7, 21, 26, 31, 36, 41, 46, 51, 100, 150, 200)
LABELS = ("A", "B")
TAGS = ("b1", "b2", "b3", "b4")
KS_SHA = "32b4215d5bf0de6d2b4600d9aaa991566907aee6e211121ace1b3ca735829bd6"
SPECIES = ("nue", "antinue", "numu", "antinumu")
TOL_PRIMAL = 1e-11
TOL_LAYERS = 1e-12
CARRY_TOL = 1e-9
M = 8


def cpu():
    t = os.times()
    return t.user + t.system


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    den = np.where(b != 0, np.abs(b), 1.0)
    return float(np.max(np.abs(a - b) / den))


# ---------------------------------------------------------------- the gate text

def gate_texts(copy_o=COPY_O, copy_p=COPY_P):
    """The G2.11e block of the copy _1o and the block "Fixed before the run" of _1p,
    verbatim."""
    s = open(copy_o).read()
    i = s.index("**G2.11e. What the truncation of the basis moves in the cells")
    j = s.index("**Compute, stage B so far", i)
    to = s[i:j].rstrip()
    s = open(copy_p).read()
    i = s.index("**Fixed before the run (what the text of G2.11e left open).**")
    j = s.index("**While the calibration runs.**", i)
    tp = s[i:j].rstrip()
    if "within 0.1% in both measures" not in to or "at most 0.001" not in tp:
        raise SystemExit("the rule is not in the quoted text")
    return to, tp


# ---------------------------------------------------------------- inputs

def layer_of_h(h_km, coarse=None):
    """Index of the coarse layer of the scheme [e_l, e_{l+1}) that holds h."""
    import layers as LY

    e = np.asarray(LY.COARSE_KM if coarse is None else coarse, float)
    k = int(np.searchsorted(e, float(h_km), side="right") - 1)
    if not 0 <= k < e.size - 1:
        raise SystemExit(f"altitude {h_km} km is in no layer")
    return k


def residual_curves(basis, X, n_max):
    """Worst entry and rms over all entries of X - P_n X, n = 0 .. n_max; and the
    per-row residuals at the n of ``keep`` are taken by ``residual_rows``."""
    C = X @ basis[:n_max].T
    R = X.copy()
    worst, rms = [float(np.abs(R).max())], [float(np.sqrt(np.mean(R ** 2)))]
    for r in range(min(n_max, basis.shape[0])):
        R -= np.outer(C[:, r], basis[r])
        worst.append(float(np.abs(R).max()))
        rms.append(float(np.sqrt(np.mean(R ** 2))))
    return np.array(worst), np.array(rms)


def residual_rows(basis, X, n):
    """Δ_n = X - P_n X per row, and its coefficients c (rows, n)."""
    C = X @ basis[:n].T
    return X - C @ basis[:n], C


def choose(R):
    """Member A: the row with the largest absolute entry; member B: the row with the
    largest rms over all its entries, the second largest if that is A."""
    worst = np.abs(R).max(axis=1)
    rms = np.sqrt(np.mean(R ** 2, axis=1))
    a = int(np.argmax(worst))
    order = [int(k) for k in np.argsort(-rms, kind="stable")]
    b = order[0] if order[0] != a else order[1]
    return a, b, worst, rms, order


def carry(f_x, nu_x, c, fmodes, nus):
    """Forbidden shares and never weight of x - Σ_j c_j (vector j)."""
    n = len(c)
    if n > fmodes.shape[0]:
        raise SystemExit(f"n = {n}: only {fmodes.shape[0]} vectors carried")
    df = f_x - np.tensordot(np.asarray(c), fmodes[:n], axes=(0, 0))
    return df, float(nu_x - np.asarray(c) @ np.asarray(nus[:n]))


def cmd_inputs(a):
    import boundary as B
    import family_b as FB
    import g2_7

    out = os.path.join(a.root, "inputs")
    names = [f"{lab}_n{n}.npz" for n in NS for lab in LABELS]
    paths = [os.path.join(out, x) for x in names] + [os.path.join(out, "inputs.json")]
    for p in paths:
        if os.path.exists(p):
            print(f"{p} exists; nothing there is ever overwritten")
            return 2
    c0, w0 = cpu(), time.time()
    bpath = os.path.join(a.b3, "basis.npz")
    bz = np.load(bpath)
    basis, fmodes, nus = bz["basis"], bz["fmodes"], bz["nu"]
    f0, f00 = bz["f0"], bz["f00"]
    ry, ks, ks_sha = g2_7.build_geometry()
    if ks_sha != str(bz["ks_sha256"]):
        raise SystemExit("the kernel set is not that of the basis")
    W1, b0 = FB.level1_weights(ks)
    _Ftr, Fho, _tr, ho, _tabs = FB.load_family(a.b3)
    if [list(m) for m in ho] != json.loads(str(bz["members_held"])):
        raise SystemExit("the held-out members are not those of the basis")
    v0, x00 = FB.vec(f0, W1, b0), FB.vec(f00, W1, b0)
    if np.abs(v0 - float(bz["norm_v0"]) * basis[0]).max() > 1e-12 * np.abs(v0).max():
        raise SystemExit("vector 0 is not v_0 / |v_0|")
    Y = bz["held_vectors"]
    X = v0[None] + (Y - x00[None])
    worst_n, rms_n = residual_curves(basis, X, basis.shape[0])
    ref = np.asarray(bz["held_residual_setting"])
    if np.abs(worst_n - ref).max() > 1e-12:
        raise SystemExit("the worst-entry curve differs from basis.npz")
    R26, _c = residual_rows(basis, X, N_CHOOSE)
    ia, ib, w26, r26, order = choose(R26)
    cw = B.chain_weights(ry, B.line_nodes())
    os.makedirs(out, exist_ok=True)
    rec = {"basis": bpath, "basis_sha256": sha256(bpath), "ks_sha256": ks_sha,
           "n_held": int(X.shape[0]), "dim": int(X.shape[1]),
           "chosen_at_n": N_CHOOSE,
           "members": {}, "inputs": {},
           "curve_setting": {"worst_entry": worst_n.tolist(), "rms": rms_n.tolist()},
           "table_setting": {str(n): {"worst_entry": float(worst_n[n]),
                                      "rms": float(rms_n[n])}
                             for n in N_TABLE if n < worst_n.size},
           "rank_by_rms_n26": [{"index": k, "member": list(ho[k]),
                                "rms": float(r26[k]), "worst_entry": float(w26[k])}
                               for k in order[:5]],
           "rank_by_worst_n26": [{"index": int(k), "member": list(ho[k]),
                                  "worst_entry": float(w26[k]), "rms": float(r26[k])}
                                 for k in np.argsort(-w26, kind="stable")[:5]]}
    for lab, k in zip(LABELS, (ia, ib)):
        m = ho[k]
        rec["members"][lab] = {"index": int(k), "member": list(m), "h_km": float(m[2]),
                               "layer": layer_of_h(m[2]),
                               "worst_entry_n26": float(w26[k]),
                               "rms_n26": float(r26[k])}
    for n in NS:
        R, C = residual_rows(basis, X, n)
        for lab, k in zip(LABELS, (ia, ib)):
            m = ho[k]
            f_x = f0 + Fho[k] - f00                       # never weight 1 + 1 - 1
            lin = float(np.abs(FB.vec(f_x, W1, b0) - X[k]).max())
            df, nu = carry(f_x, 1.0, C[k], fmodes, nus)
            err = float(np.abs(FB.vec(df, W1, b0) - R[k]).max())
            if max(lin, err) > CARRY_TOL:
                raise SystemExit(f"{lab} n = {n}: carriage {lin:.2e} / {err:.2e}")
            Dc = FB.mode_deficit(df, nu, W1, b0, cw)
            never = cw[4]
            info = {"label": lab, "n": n, "member": list(m), "member_index": int(k),
                    "h_km": float(m[2]), "layer": layer_of_h(m[2]),
                    "worst_entry": float(np.abs(R[k]).max()),
                    "rms": float(np.sqrt(np.mean(R[k] ** 2))),
                    "never_weight": nu, "carry_err_member": lin,
                    "carry_err_residual": err,
                    "Dc_max_abs": float(np.abs(Dc).max()),
                    "Dc_max_abs_never": float(np.abs(Dc[never]).max())
                    if never.any() else 0.0,
                    "Dc_max_abs_reaching": float(np.abs(Dc[~never]).max()),
                    "never_chains": int(never.sum()), "ks_sha256": ks_sha,
                    "basis_sha256": rec["basis_sha256"]}
            p = os.path.join(out, f"{lab}_n{n}.npz")
            np.savez(p, Dc=Dc, df=df, delta=R[k], coef=C[k], info_json=json.dumps(info))
            info["file"] = p
            info["sha256"] = sha256(p)
            rec["inputs"][f"{lab}_n{n}"] = info
            print(json.dumps(info), flush=True)
    rec["cost"] = {"core_s": cpu() - c0, "wall_s": time.time() - w0}
    rec["command"] = " ".join(sys.argv)
    rec["script_sha256"] = sha256(os.path.abspath(__file__))
    with open(paths[-1], "w") as fh:
        json.dump(rec, fh, indent=1)
    print("setting, held-out residual: n, worst entry, rms")
    for n in N_TABLE:
        if n < worst_n.size:
            print(f"  {n:4d} {worst_n[n]:.3e} {rms_n[n]:.3e}")
    return 0


# ---------------------------------------------------------------- evaluate

def load_ks():
    import kernelset as K

    import g2_7
    return K.KernelSet.load(g2_7.KS_PATH)


def cells_of(mu0, I0, dI, tl, ks):
    """Cells of I0 + Σ dI as ``run_solve3d.py combine`` forms them (M = 8)."""
    import assemble3d as A3

    return A3.azimuth_cells(mu0, A3.azimuth_table(I0, dI, tl, M=M), ks)


def phi0_of(mu0, I0, ks):
    import assemble3d as A3

    return A3.phi0_cells(mu0, I0, ks)


def frozen_state(l1):
    f = np.load(os.path.join(l1, "tangents_b1.npz"))
    c = json.loads(str(f["cost_json"]))
    return {"I": np.asarray(f["I"]), "F_ground": np.asarray(f["F_ground"]),
            "guard": c["guard"], "M": c["M"], "ks_sha256": c["ks_sha256"],
            "cells": dict(np.load(os.path.join(l1, "cells_M8.npz")))}


def load_solve(d, info, fz):
    """Checked tangents of one solve: I0, mu0, tangents, dI, dI_layers, checks."""
    import layers as LY

    want = info["sha256"]
    if sha256(info["file"]) != want:
        raise SystemExit(f"{info['file']}: sha256 differs from inputs.json")
    I0 = mu0 = None
    tl, dI, dIL, chk = [], [], [], []
    for t in TAGS:
        p = os.path.join(d, f"tangents_{t}.npz")
        f = np.load(p)
        c = json.loads(str(f["cost_json"]))
        b = c["boundary"]
        if b.get("deficit_sha256") != want:
            raise SystemExit(f"{p}: deficit sha256 differs from inputs.json")
        if not b.get("layers") or "dI_layers" not in f.files:
            raise SystemExit(f"{p}: no layers")
        if not np.array_equal(f["layer_edges_km"], np.asarray(LY.FINE_KM, float)):
            raise SystemExit(f"{p}: other layers")
        if c["M"] != fz["M"] or c["ks_sha256"] != fz["ks_sha256"] \
                or c["guard"] != fz["guard"]:
            raise SystemExit(f"{p}: M, kernel set or guard not those of level1")
        exact = bool(np.array_equal(f["I"], fz["I"])
                     and np.array_equal(f["F_ground"], fz["F_ground"]))
        dp = max(rel(f["I"], fz["I"]), rel(f["F_ground"], fz["F_ground"]))
        if not (exact or dp <= TOL_PRIMAL):
            raise SystemExit(f"{p}: the primal is not that of caps_G29/level1 "
                             f"({dp:.2e})")
        den = float(np.abs(f["dI"]).max())
        dl = float(np.abs(f["dI_layers"].sum(axis=0) - f["dI"]).max()) / (
            den if den > 0 else 1.0)
        if dl > TOL_LAYERS:
            raise SystemExit(f"{p}: control (i) {dl:.2e}")
        if I0 is None:
            I0, mu0 = np.asarray(f["I"]), np.asarray(f["mu0"])
        elif not np.array_equal(f["I"], I0):
            raise SystemExit(f"{d}: the primal differs between files")
        tl += [(int(m), str(q)) for m, q in zip(f["orders"], f["parts"])]
        dI.append(f["dI"])
        dIL.append(f["dI_layers"])
        chk.append({"tag": t, "primal_bit_for_bit": exact, "primal_max_rel": dp,
                    "control_i": dl, "sha256": sha256(p)})
    need = {(m, q) for m in range(M + 1) for q in "cs" if not (q == "s" and m == 0)}
    if set(tl) != need or len(tl) != len(need):
        raise SystemExit(f"{d}: orders {sorted(tl)}")
    return I0, mu0, tl, np.concatenate(dI), np.concatenate(dIL, axis=1), chk


def stats(dKK, bands, worst, rms_in):
    a = np.abs(dKK)
    i = np.unravel_index(np.argmax(a), a.shape)
    mx = float(a[i])
    return {"max_abs_dKK": mx,
            "at": {"species": SPECIES[i[0]], "band": int(i[1]),
                   "band_GeV": [float(bands[i[1]]), float(bands[i[1] + 1])],
                   "row": int(i[2]), "az_bin": int(i[3]), "dKK": float(dKK[i])},
            "n_above_1e-3": int(np.sum(a > LIMIT)),
            "n_above_5e-4": int(np.sum(a > HALF)),
            "rms": float(np.sqrt(np.mean(dKK ** 2))),
            "mean_signed": float(dKK.mean()),
            "max_per_species": a.max(axis=(1, 2, 3)).tolist(),
            "max_per_band": a.max(axis=(0, 2, 3)).tolist(),
            "max_per_row": a.max(axis=(0, 1, 3)).tolist(),
            "mean_signed_per_band": dKK.mean(axis=(0, 2, 3)).tolist(),
            "mean_signed_per_row": dKK.mean(axis=(0, 1, 3)).tolist(),
            "ratio_to_worst_entry": mx / worst if worst > 0 else None,
            "ratio_to_rms": mx / rms_in if rms_in > 0 else None,
            "within": bool(np.all(a <= LIMIT))}


def evaluate_solve(d, info, fz, ks, recompute_cells=True):
    import assemble_local as AL

    I0, mu0, tl, dI, dIL, chk = load_solve(d, info, fz)
    fc = fz["cells"]
    phi_cut = cells_of(mu0, I0, dI, tl, ks)
    phi_0 = phi0_of(mu0, I0, ks)
    cpath = os.path.join(d, "cells_M8.npz")
    cells_file = None
    if os.path.exists(cpath):
        cf = np.load(cpath)
        if not (np.array_equal(cf["phi_cut"], phi_cut)
                and np.array_equal(cf["phi_0"], phi_0)):
            raise SystemExit(f"{d}: cells_M8.npz is not the cells of its tangents")
        cells_file = sha256(cpath)
    d0 = rel(phi_0, fc["phi_0"])
    if d0 > TOL_PRIMAL:
        raise SystemExit(f"{d}: phi_0 differs from level1 ({d0:.2e})")
    den = fc["phi_cut"]
    dKK = (phi_cut - phi_0[..., None]) / den
    coarse = AL.fine_to_layers(dIL, "coarse")          # (13, n_t, ...)
    dKL = np.stack([(cells_of(mu0, I0, coarse[k], tl, ks) - phi_0[..., None]) / den
                    for k in range(coarse.shape[0])])
    bands = fc["e_band_edges_GeV"]
    w, r = float(info["worst_entry"]), float(info["rms"])
    own = int(info["layer"])
    return {"label": info["label"], "n": int(info["n"]), "member": info["member"],
            "h_km": info["h_km"], "layer": own,
            "worst_entry": w, "rms_entry": r, "never_weight": info["never_weight"],
            "deficit_file": info["file"], "deficit_sha256": info["sha256"],
            "all_layers": stats(dKK, bands, w, r),
            "own_layer": stats(dKL[own], bands, w, r),
            "max_per_layer": np.abs(dKL).max(axis=(1, 2, 3, 4)).tolist(),
            "sum_of_layers_vs_all": float(np.abs(dKL.sum(axis=0) - dKK).max()),
            "phi_0_max_rel_level1": d0, "cells_file_sha256": cells_file,
            "files": chk}


def within_both(e):
    return e["all_layers"]["within"] and e["own_layer"]["within"]


def what_follows(code):
    return {
        0: "Both members within 0.1% in both measures at n = 26: stop point 1 is "
           "lifted. The first block starts and the plan goes on as registered.",
        10: "Not both members within 0.1% in both measures at n = 26: by the rule "
            "the same two members are solved at n = 51 (inputs made with those at "
            "n = 26). This is the interim file, not the result file.",
        20: "Not within at n = 26; both members within 0.1% in both measures at "
            "n = 51: the plan goes on, and the PI is told that the basis will need "
            "about 51 vectors.",
        30: "Not within at n = 26, and not within at n = 51: the manager recommends "
            "to stop the scheme in this form, and the matter goes to the PI.",
    }[code]


def _fmt_cell(at):
    return (f"{at['species']}, {at['band_GeV'][0]:.3g}-{at['band_GeV'][1]:.3g} GeV, "
            f"row {at['row']}, az {at['az_bin']}")


def render(res, texts, title):
    import layers as LY

    ce = LY.COARSE_KM
    labs = [f"[{ce[k]:g}, {ce[k + 1]:g})" for k in range(len(ce) - 1)]
    L = [f"# {title}", "", "## The text of G2.11e (copy `stageA/GATES_STAGE_A_1o.md`)",
         "", texts[0], "", "## Fixed before the run (copy "
         "`stageA/GATES_STAGE_A_1p.md`)", "", texts[1], "",
         f"## {res['branch']}", "", res["what_follows"], "",
         "Within 0.1%: every one of the 4800 cells has |ΔK|/K <= 0.001, unrounded. "
         "ΔK/K = (phi_cut - phi_0) / phi_cut of `caps_G29/level1`. Measure 1: the "
         "residual at all layers alike; measure 2: the response from the coarse layer "
         "that holds the member's altitude alone (both branches).", ""]
    for n in sorted(res["ranks"], key=int):
        L += [f"### n = {n}", "",
              "| member | (c, φ, h km, offset, L km) | worst entry of Δ_n (B0) | rms of "
              "Δ_n | never weight | measure | largest \\|ΔK\\|/K | cell | > 0.1% / "
              "> 0.05% | rms | / worst entry | / rms of Δ_n | within |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab in LABELS:
            e = res["ranks"][n][lab]
            for key, name in (("all_layers", "all layers"),
                              ("own_layer", f"own layer {labs[e['layer']]} km")):
                s = e[key]
                L.append(f"| {lab} | {tuple(e['member'])} | {e['worst_entry']:.3e} | "
                         f"{e['rms_entry']:.3e} | {e['never_weight']:+.2e} | {name} | "
                         f"{s['max_abs_dKK']:.4%} | {_fmt_cell(s['at'])} | "
                         f"{s['n_above_1e-3']} / {s['n_above_5e-4']} | {s['rms']:.2e} "
                         f"| {s['ratio_to_worst_entry']:.3f} | {s['ratio_to_rms']:.2f}"
                         f" | {'yes' if s['within'] else 'no'} |")
        L += ["", "Largest |ΔK|/K of every single layer (km; both branches):", "",
              "| member | " + " | ".join(labs) + " |",
              "|---|" + "---|" * len(labs)]
        for lab in LABELS:
            e = res["ranks"][n][lab]
            L.append(f"| {lab} | " + " | ".join(f"{x:.2e}" for x in e["max_per_layer"])
                     + " |")
        for key, lab2 in (("species", "species (nue, antinue, numu, antinumu)"),
                          ("band", "band"), ("row", "row (cos Z)")):
            L += ["", f"Largest |ΔK|/K per {lab2}:", ""]
            for lab in LABELS:
                for m in ("all_layers", "own_layer"):
                    L.append(f"- {lab}, {m.replace('_', ' ')}: " + ", ".join(
                        f"{x:.2e}" for x in res["ranks"][n][lab][m][f"max_per_{key}"]))
        for key in ("band", "row"):
            L += ["", f"Mean signed ΔK/K per {key}:", ""]
            for lab in LABELS:
                for m in ("all_layers", "own_layer"):
                    L.append(f"- {lab}, {m.replace('_', ' ')}: " + ", ".join(
                        f"{x:+.1e}" for x in
                        res["ranks"][n][lab][m][f"mean_signed_per_{key}"]))
        L += ["", "Checks and inputs:", ""]
        for lab in LABELS:
            e = res["ranks"][n][lab]
            pr = max(f["primal_max_rel"] for f in e["files"])
            bb = all(f["primal_bit_for_bit"] for f in e["files"])
            ci = max(f["control_i"] for f in e["files"])
            L.append(f"- {lab}: `{e['deficit_file']}` sha256 {e['deficit_sha256']}; "
                     f"primal {'bit for bit' if bb else f'max rel {pr:.1e}'}; control "
                     f"(i) {ci:.1e}; sum of the layers against all layers "
                     f"{e['sum_of_layers_vs_all']:.1e}; cells file "
                     f"{e['cells_file_sha256']}")
        L.append("")
    L += ["Command:", "", f"    {res['command']}", "",
          f"Script sha256: {res['script_sha256']}", ""]
    return "\n".join(L)


def _write_once(md, js, res, text):
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; never overwritten")
    os.makedirs(os.path.dirname(md), exist_ok=True)
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1)
    with open(md, "x") as fh:
        fh.write(text)


def cmd_evaluate(a):
    res_md, res_js = (os.path.join(a.outdir, "G2.11e" + s) for s in (".md", ".json"))
    int_md, int_js = (os.path.join(a.outdir, "interim_n26" + s)
                      for s in (".md", ".json"))
    if os.path.exists(res_md) or os.path.exists(res_js):
        print(f"{res_md} exists; the result file is written once")
        return 2
    if a.n == 26 and (os.path.exists(int_md) or os.path.exists(int_js)):
        print(f"{int_md} exists; n = 26 is evaluated once")
        return 2
    if a.n == 51 and not os.path.exists(int_js):
        raise SystemExit("n = 51 is evaluated only after the interim file of n = 26")
    texts = gate_texts(a.copy_o, a.copy_p)
    rec = json.load(open(os.path.join(a.root, "inputs", "inputs.json")))
    fz = frozen_state(a.l1)
    ks = load_ks()
    ranks = {}
    for n in ((26,) if a.n == 26 else (26, 51)):
        ranks[str(n)] = {lab: evaluate_solve(os.path.join(a.root, f"{lab}_n{n}"),
                                             rec["inputs"][f"{lab}_n{n}"], fz, ks)
                         for lab in LABELS}
    ok = {n: all(within_both(e) for e in ranks[n].values()) for n in ranks}
    if a.n == 51:
        prev = json.load(open(int_js))
        for lab in LABELS:
            for m in ("all_layers", "own_layer"):
                if prev["ranks"]["26"][lab][m]["max_abs_dKK"] != \
                        ranks["26"][lab][m]["max_abs_dKK"]:
                    raise SystemExit("n = 26 does not reproduce the interim file")
        if ok["26"]:
            raise SystemExit("the interim file says n = 26 is within: no n = 51")
        code = 20 if ok["51"] else 30
    else:
        code = 0 if ok["26"] else 10
    branch = {0: "Result: within at n = 26 (stop point 1 lifted)",
              10: "Interim: not within at n = 26 (go on to n = 51)",
              20: "Result: not within at n = 26, within at n = 51",
              30: "Result: not within at n = 26 nor at n = 51"}[code]
    res = {"gate": "G2.11e", "limit": LIMIT, "exit_code": code, "branch": branch,
           "what_follows": what_follows(code), "within": ok, "ranks": ranks,
           "members": rec["members"], "inputs_json_sha256":
           sha256(os.path.join(a.root, "inputs", "inputs.json")),
           "level1": a.l1, "command": " ".join(sys.argv),
           "script_sha256": sha256(os.path.abspath(__file__)),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    title = ("G2.11e: what the truncation of the basis moves in the cells"
             + (" (INTERIM, not the result file)" if code == 10 else ""))
    text = render(res, texts, title)
    if code == 10:
        _write_once(int_md, int_js, res, text)
    else:
        _write_once(res_md, res_js, res, text)
    print(text)
    return code


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("inputs", "evaluate"))
    ap.add_argument("--n", type=int, choices=NS, default=26)
    ap.add_argument("--b3", default=B3)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--l1", default=L1)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--copy-o", default=COPY_O)
    ap.add_argument("--copy-p", default=COPY_P)
    a = ap.parse_args(argv)
    return cmd_inputs(a) if a.cmd == "inputs" else cmd_evaluate(a)


if __name__ == "__main__":
    sys.exit(main())
