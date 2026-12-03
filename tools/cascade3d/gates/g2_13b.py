"""Gate G2.13(b), the held-out members at full scale (stage B; text:
``stageA/GATES_STAGE_A_1m.md`` with decision 2 of ``_1n``; plan
``stageB/PHASE_B4_PLAN.md`` Q4).  Three residual solves at the n that G2.12 fixed.

``inputs --n N`` (no solve): the held-out members in the setting (as G2.11e),
x = v_0 + m - m(0, 0), and Δ_n = x - P_n x on the registered basis.  The members:
M (the largest absolute entry of Δ_n over the 228), and R1, R2, drawn from the other
227 in their stored order by ``numpy.random.default_rng(20261202).choice(227, 2,
replace=False)``.  Each Δ_n carried to a deficit as in G2.11e (``g2_11e.carry``,
``family_b.mode_deficit``; never weight 1 - Σ c_j nu_j).  If an input is the deficit
of a G2.11e input (A or B at n = 26 or 51) to rounding (1e-12), that solve is used and
not run twice (its input file and solve directory are named in ``inputs.json``).
Writes ``caps_G213b/n<NN>/inputs/``, never overwritten.

``evaluate --n N``: per member the checks and the two measures of G2.11e
(``g2_11e.evaluate_solve``: all layers alike; the member's own layer, decision 2) and
every single layer.  The rule as registered: pass if for each of the three the
largest |ΔK|/K is at most 0.1% in both measures (a cell within if |ΔK|/K <= 0.001,
unrounded).  One result file ``gates/G2.13b/G2.13b_n<NN>.md`` + ``.json``, never
overwritten.  Exit 0 pass, 1 fail, 2 refused.

The limit of the measure at all layers alike is with the PI (``_1t``): the gate does
not run before the PI has answered.  This script holds the registered rule.

Usage::

    taskset -c 4-7 $PY tools/cascade3d/gates/g2_13b.py inputs --n N
    taskset -c 0-3 $PY tools/cascade3d/gates/g2_13b.py evaluate --n N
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

import g2_11e as E  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
B3 = os.path.join(S, "stageB", "b3")
ROOT = os.path.join(S, "caps_G213b")
G211E = os.path.join(S, "caps_G211e")
L1 = os.path.join(S, "caps_G29", "level1")
OUTDIR = os.path.join(S, "gates", "G2.13b")
COPY = os.path.join(S, "stageA", "GATES_STAGE_A_1m.md")
COPY_N = os.path.join(S, "stageA", "GATES_STAGE_A_1n.md")
LIMIT = 1e-3
SEED = 20261202
LABELS = ("M", "R1", "R2")


def gate_texts(copy=COPY, copy_n=COPY_N):
    s = open(copy).read()
    i = s.index("**G2.13 The lattice of coefficients")
    j = s.index("**G2.4(c)", i)
    s2 = open(copy_n).read()
    k = s2.index("**Decision 2. The second measure of G2.13(b).**")
    m = s2.index("**Decision 3.", k)
    return s[i:j].rstrip(), s2[k:m].rstrip()


def choose(R):
    """Index of M (largest absolute entry) and of R1, R2 (the draw over the other
    227 in their stored order)."""
    worst = np.abs(R).max(axis=1)
    im = int(np.argmax(worst))
    other = [k for k in range(R.shape[0]) if k != im]
    pick = np.random.default_rng(SEED).choice(len(other), 2, replace=False)
    return im, int(other[pick[0]]), int(other[pick[1]])


def reuse_g211e(n, member, Dc, root=G211E, tol=1e-12):
    """(input file, solve dir, relative difference) of a G2.11e input of the same
    member and n whose deficit agrees to rounding (relative ``tol``; another number
    of BLAS threads changes the last bits), else None."""
    p = os.path.join(root, "inputs", "inputs.json")
    if not os.path.exists(p):
        return None
    rec = json.load(open(p))["inputs"]
    for lab in ("A", "B"):
        info = rec.get(f"{lab}_n{n}")
        if info is None or info["member"] != list(member):
            continue
        with np.load(info["file"]) as f:
            d = float(np.abs(f["Dc"] - Dc).max() / np.abs(Dc).max())
        if d <= tol:
            return info["file"], os.path.join(root, f"{lab}_n{n}"), d
    return None


def cmd_inputs(a):
    import boundary as B
    import family_b as FB
    import g2_7

    d = os.path.join(a.root, f"n{a.n:02d}", "inputs")
    js = os.path.join(d, "inputs.json")
    if os.path.exists(js):
        print(f"{js} exists; never overwritten")
        return 2
    c0 = os.times()
    bpath = os.path.join(a.b3, "basis.npz")
    bz = np.load(bpath)
    basis, fmodes, nus, f0, f00 = (bz[k] for k in ("basis", "fmodes", "nu", "f0",
                                                    "f00"))
    if a.n > fmodes.shape[0]:
        raise SystemExit(f"n = {a.n}: only {fmodes.shape[0]} vectors carried")
    ry, ks, ks_sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    _Ftr, Fho, _tr, ho, _t = FB.load_family(a.b3)
    v0, x00 = FB.vec(f0, W1, b0), FB.vec(f00, W1, b0)
    X = v0[None] + (bz["held_vectors"] - x00[None])
    R, C = E.residual_rows(basis, X, a.n)
    picks = choose(R)
    cw = B.chain_weights(ry, B.line_nodes())
    os.makedirs(d, exist_ok=True)
    rec = {"n": a.n, "basis_sha256": E.sha256(bpath), "seed": SEED, "inputs": {}}
    for lab, k in zip(LABELS, picks):
        m = ho[k]
        df, nu = E.carry(f0 + Fho[k] - f00, 1.0, C[k], fmodes, nus)
        err = float(np.abs(FB.vec(df, W1, b0) - R[k]).max())
        if err > E.CARRY_TOL:
            raise SystemExit(f"{lab}: carriage {err:.2e}")
        Dc = FB.mode_deficit(df, nu, W1, b0, cw)
        info = {"label": lab, "n": a.n, "member": list(m), "member_index": k,
                "h_km": float(m[2]), "layer": E.layer_of_h(m[2]),
                "worst_entry": float(np.abs(R[k]).max()),
                "rms": float(np.sqrt(np.mean(R[k] ** 2))), "never_weight": nu,
                "carry_err": err, "ks_sha256": ks_sha}
        hit = reuse_g211e(a.n, m, Dc, a.g211e)
        if hit is not None:
            info.update(file=hit[0], sha256=E.sha256(hit[0]), solve_dir=hit[1],
                        reused="the G2.11e input and solve (not run twice)",
                        reused_rel_diff=hit[2])
        else:
            p = os.path.join(d, f"{lab}.npz")
            np.savez(p, Dc=Dc, df=df, delta=R[k], coef=C[k],
                     info_json=json.dumps(info))
            os.chmod(p, 0o444)
            info.update(file=p, sha256=E.sha256(p),
                        solve_dir=os.path.join(a.root, f"n{a.n:02d}", lab))
        rec["inputs"][lab] = info
        print(json.dumps(info), flush=True)
    c1 = os.times()
    rec["cpu_s"] = sum(c1[:2]) - sum(c0[:2])
    rec["script_sha256"] = E.sha256(os.path.abspath(__file__))
    with open(js, "x") as fh:
        json.dump(rec, fh, indent=1)
    return 0


def cmd_evaluate(a):
    md, js = (os.path.join(a.outdir, f"G2.13b_n{a.n:02d}" + s) for s in (".md",
                                                                          ".json"))
    for p in (md, js):
        if os.path.exists(p):
            print(f"{p} exists; the result file is written once")
            return 2
    t13, tdec = gate_texts(a.copy, a.copy_n)
    rec = json.load(open(os.path.join(a.root, f"n{a.n:02d}", "inputs",
                                      "inputs.json")))
    fz = E.frozen_state(a.l1)
    ks = E.load_ks()
    ev = {lab: E.evaluate_solve(rec["inputs"][lab]["solve_dir"], rec["inputs"][lab],
                                fz, ks) for lab in LABELS}
    ok = all(E.within_both(e) for e in ev.values())
    res = {"gate": "G2.13b", "n": a.n, "limit": LIMIT,
           "verdict": "PASS" if ok else "FAIL", "members": ev,
           "inputs": rec["inputs"], "command": " ".join(sys.argv),
           "script_sha256": E.sha256(os.path.abspath(__file__)),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    L = [f"# Gate G2.13(b): held-out members at full scale (n = {a.n})", "",
         "Gate text (copy `stageA/GATES_STAGE_A_1m.md`):", "", t13, "",
         "Decision 2 (copy `stageA/GATES_STAGE_A_1n.md`):", "", tdec, "",
         f"## Result: **{res['verdict']}**", "",
         ("each of the three within 0.1% in both measures" if ok else
          "fail of (b): to the PI with the numbers"), "",
         "| member | (c, φ, h km, offset, L km) | worst entry | rms of Δ_n | measure "
         "| largest \\|ΔK\\|/K | cell | > 0.1% / > 0.05% | within |",
         "|---|---|---|---|---|---|---|---|---|"]
    for lab in LABELS:
        e = ev[lab]
        for key in ("all_layers", "own_layer"):
            s = e[key]
            L.append(f"| {lab} | {tuple(e['member'])} | {e['worst_entry']:.3e} | "
                     f"{e['rms_entry']:.3e} | {key.replace('_', ' ')} | "
                     f"{s['max_abs_dKK']:.4%} | {E._fmt_cell(s['at'])} | "
                     f"{s['n_above_1e-3']} / {s['n_above_5e-4']} | "
                     f"{'yes' if s['within'] else 'no'} |")
    L += ["", "Largest |ΔK|/K of every single layer:", ""]
    for lab in LABELS:
        L.append(f"- {lab}: " + ", ".join(f"{x:.2e}" for x in
                                          ev[lab]["max_per_layer"]))
    L += ["", "Inputs and solves:", ""] + [
        f"- {lab}: `{rec['inputs'][lab]['file']}` sha256 "
        f"{rec['inputs'][lab]['sha256']}; solve `{rec['inputs'][lab]['solve_dir']}`"
        + (" (reused from G2.11e)" if "reused" in rec["inputs"][lab] else "")
        for lab in LABELS]
    L += ["", "Command:", "", f"    {res['command']}", "",
          f"Script sha256: {res['script_sha256']}", ""]
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1)
    with open(md, "x") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("inputs", "evaluate"))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--b3", default=B3)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--g211e", default=G211E)
    ap.add_argument("--l1", default=L1)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--copy", default=COPY)
    ap.add_argument("--copy-n", default=COPY_N)
    a = ap.parse_args(argv)
    return cmd_inputs(a) if a.cmd == "inputs" else cmd_evaluate(a)


if __name__ == "__main__":
    sys.exit(main())
