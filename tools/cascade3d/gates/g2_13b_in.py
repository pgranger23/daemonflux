"""G2.13(b) in the convention "in" at n = 41 (order AA, AA4; the rule of
``stageA/GATES_STAGE_A_2q.md``, "n and the members of G2.13(b) for 'in'"; the pass
line of the PI's word, ``stageA/GATES_STAGE_A_2j.md``, "G2.13(b) as it stands from
now on").

``inputs`` (no solve): the 228 held-out members "in" (``stageB/b8_g214/
family_in_part00of01.npz``, kind "h", in the order of their stored index, which is
the order of ``family_b.used_lists()``), each in the setting x = v_0 + m - m(0, 0)
(``lattice_in.family_in_coefs``); the 41 vectors: the 26 registered
(``stageB/b3/basis.npz``) then the extra modes 1..15 (``stageB/b9_in/extra_KK.npz``,
key ``vector``), orthonormal to 1e-13 (checked); the projection that gives the scheme
its coefficients, c = V x; the residual Δ = x - Vᵀ c in the registered vector measure
(level 1, entries over B0).  The members: M, the largest |entry| of Δ over the 228; R1,
R2 from the other 227 in stored order by ``numpy.random.default_rng(20261202).choice(
227, 2, replace=False)``.  Each Δ carried to a deficit as in G2.11e and G2.13(b)
(``g2_11e.carry`` with the forbidden-share forms of the 41 vectors: ``basis.npz``
``fmodes``/``nu`` and the extra modes' ``f``/``nu``; ``family_b.mode_deficit`` on the
chain weights).  Writes ``caps_G213b_in/n41/inputs/`` (M.npz, R1.npz, R2.npz,
inputs.json), never overwritten.

``evaluate`` (after the three solves; not run by the agent): per member the checks and
the two measures of G2.11e (``g2_11e.evaluate_solve``: the member's own layer, as the
scheme attaches it; all layers alike) and every single layer.  Pass: for each of the
three, the largest |ΔK|/K at most 0.1% at its own layer and at most 0.5% at all layers
alike.  One result file ``gates/G2.13b_in/G2.13b_in_n41.md`` + ``.json``, never
overwritten.  Exit 0 pass, 1 fail, 2 refused.

Usage::

    OMP_NUM_THREADS=1 taskset -c 8 $PY tools/cascade3d/gates/g2_13b_in.py inputs
    OMP_NUM_THREADS=1 taskset -c 4 $PY tools/cascade3d/gates/g2_13b_in.py evaluate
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
SB = os.path.join(S, "stageB")
ROOT = os.path.join(S, "caps_G213b_in")
L1 = os.path.join(S, "caps_G29", "level1")
OUTDIR = os.path.join(S, "gates", "G2.13b_in")
COPY_13 = os.path.join(S, "stageA", "GATES_STAGE_A_1m.md")
COPY_PASS = os.path.join(S, "stageA", "GATES_STAGE_A_2j.md")
COPY_RULE = os.path.join(S, "stageA", "GATES_STAGE_A_2q.md")
N_REG, N_EXT = 26, 15
N = N_REG + N_EXT
LIM_OWN, LIM_ALL = 1e-3, 5e-3
SEED = 20261202
LABELS = ("M", "R1", "R2")
ORTH_TOL = 1e-12


def texts(c13=COPY_13, cp=COPY_PASS, cr=COPY_RULE):
    def cut(path, a, b):
        s = open(path).read()
        i = s.index(a)
        return s[i:s.index(b, i)].rstrip()
    return (cut(c13, "**G2.13 The lattice of coefficients", "**G2.4(c)"),
            cut(cp, "**G2.13(b) as it stands from now on.**", "**G2.15(a3)"),
            cut(cr, "**n and the members of G2.13(b) for \"in\"**", "**Order AA**"))


def vectors(sb=SB):
    """(V (41, dim), forms (41, ...), nus (41,), f0, f00, basis sha)."""
    bpath = os.path.join(sb, "b3", "basis.npz")
    bz = np.load(bpath)
    V = [bz["basis"][:N_REG]]
    F = [bz["fmodes"][:N_REG]]
    nus = list(bz["nu"][:N_REG])
    for m in range(1, N_EXT + 1):
        d = np.load(os.path.join(sb, "b9_in", f"extra_{m:02d}.npz"))
        V.append(d["vector"][None])
        F.append(d["f"][None])
        nus.append(float(d["nu"]))
    V = np.concatenate(V)
    G = V @ V.T
    err = float(np.abs(G - np.eye(V.shape[0])).max())
    if err > ORTH_TOL:
        raise SystemExit(f"the 41 vectors are not orthonormal ({err:.2e})")
    return V, np.concatenate(F), np.array(nus), bz["f0"], bz["f00"], E.sha256(
        bpath), err


def held_in(sb=SB):
    """The held-out forbidden shares "in" (228, ...) in stored-index order, and the
    members."""
    import family_b as FB

    _tr, ho = FB.used_lists()
    d = np.load(os.path.join(sb, "b8_g214", "family_in_part00of01.npz"))
    if str(d["conv"]) != "in":
        raise SystemExit("not the family 'in'")
    Fh = [None] * len(ho)
    for f, k, i in zip(d["F"], d["kind"], d["index"]):
        if str(k) == "h":
            Fh[int(i)] = f
    if any(f is None for f in Fh):
        raise SystemExit("a held-out member is missing")
    mem = [tuple(m) for m, k in zip(json.loads(str(d["members"])), d["kind"])
           if str(k) == "h"]
    if [tuple(x) for x in mem] != [tuple(x) for x in ho]:
        raise SystemExit("the stored members are not those of used_lists()")
    return np.stack(Fh), ho


def choose(R, seed=SEED):
    worst = np.abs(R).max(axis=1)
    im = int(np.argmax(worst))
    other = [k for k in range(R.shape[0]) if k != im]
    pick = np.random.default_rng(seed).choice(len(other), 2, replace=False)
    return im, int(other[pick[0]]), int(other[pick[1]])


def cmd_inputs(a):
    import boundary as B
    import family_b as FB
    import g2_7

    d = os.path.join(a.root, f"n{N}", "inputs")
    js = os.path.join(d, "inputs.json")
    for p in [js] + [os.path.join(d, f"{lab}.npz") for lab in LABELS]:
        if os.path.exists(p):
            print(f"{p} exists; never overwritten")
            return 2
    c0 = os.times()
    V, Fm, nus, f0, f00, bsha, orth = vectors(a.sb)
    ry, ks, ks_sha = g2_7.build_geometry()
    W1, b0 = FB.level1_weights(ks)
    Fh, ho = held_in(a.sb)
    v0, x00 = FB.vec(f0, W1, b0), FB.vec(f00, W1, b0)
    X = np.stack([v0 + FB.vec(f, W1, b0) - x00 for f in Fh])
    C = X @ V.T
    R = X - C @ V
    picks = choose(R)
    cw = B.chain_weights(ry, B.line_nodes())
    os.makedirs(d, exist_ok=True)
    worst_all = np.abs(R).max(axis=1)
    rms_all = np.sqrt(np.mean(R ** 2, axis=1))
    rec = {"n": N, "vectors": "26 registered (b3/basis.npz) then extra modes 1..15 "
           "(b9_in)", "orthonormality_err": orth, "basis_sha256": bsha,
           "extra_sha256": {m: E.sha256(os.path.join(a.sb, "b9_in",
                                                     f"extra_{m:02d}.npz"))
                            for m in range(1, N_EXT + 1)},
           "family_in_sha256": E.sha256(os.path.join(a.sb, "b8_g214",
                                                     "family_in_part00of01.npz")),
           "seed": SEED, "rms_residual_all_228": float(np.sqrt(np.mean(R ** 2))),
           "worst_entry_all_228_max": float(worst_all.max()),
           "worst_entry_all_228_median": float(np.median(worst_all)),
           "rms_per_member_median": float(np.median(rms_all)), "inputs": {}}
    for lab, k in zip(LABELS, picks):
        m = ho[k]
        df, nu = E.carry(f0 + Fh[k] - f00, 1.0, C[k], Fm, nus)
        err = float(np.abs(FB.vec(df, W1, b0) - R[k]).max())
        if err > E.CARRY_TOL:
            raise SystemExit(f"{lab}: carriage {err:.2e}")
        Dc = FB.mode_deficit(df, nu, W1, b0, cw)
        info = {"label": lab, "n": N, "member": list(m), "member_index": k,
                "h_km": float(m[2]), "layer": E.layer_of_h(m[2]),
                "worst_entry": float(worst_all[k]), "rms": float(rms_all[k]),
                "never_weight": nu, "carry_err": err, "ks_sha256": ks_sha}
        p = os.path.join(d, f"{lab}.npz")
        np.savez(p, Dc=Dc, df=df, delta=R[k], coef=C[k], info_json=json.dumps(info))
        os.chmod(p, 0o444)
        info.update(file=p, sha256=E.sha256(p),
                    solve_dir=os.path.join(a.root, f"n{N}", lab))
        rec["inputs"][lab] = info
        print(json.dumps(info), flush=True)
    c1 = os.times()
    rec["cpu_s"] = sum(c1[:2]) - sum(c0[:2])
    rec["script_sha256"] = E.sha256(os.path.abspath(__file__))
    rec["command"] = " ".join([os.path.basename(sys.executable)] + sys.argv)
    with open(js, "x") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "inputs"}, indent=1))
    return 0


def verdict(ev):
    rows = {lab: {"own": e["own_layer"]["max_abs_dKK"] <= LIM_OWN,
                  "all": e["all_layers"]["max_abs_dKK"] <= LIM_ALL}
            for lab, e in ev.items()}
    return all(r["own"] and r["all"] for r in rows.values()), rows


def cmd_evaluate(a):
    md, js = (os.path.join(a.outdir, f"G2.13b_in_n{N}" + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            print(f"{p} exists; the result file is written once")
            return 2
    t13, tpass, trule = texts()
    rec = json.load(open(os.path.join(a.root, f"n{N}", "inputs", "inputs.json")))
    fz = E.frozen_state(a.l1)
    ks = E.load_ks()
    ev = {lab: E.evaluate_solve(rec["inputs"][lab]["solve_dir"], rec["inputs"][lab],
                                fz, ks) for lab in LABELS}
    ok, rows = verdict(ev)
    res = {"gate": "G2.13b", "convention": "in", "n": N,
           "limits": {"own_layer": LIM_OWN, "all_layers": LIM_ALL},
           "verdict": "PASS" if ok else "FAIL", "within": rows, "members": ev,
           "inputs": rec["inputs"],
           "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
           "script_sha256": E.sha256(os.path.abspath(__file__)),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    L = [f"# Gate G2.13(b) in the convention \"in\" (n = {N})", "",
         "Gate text (copy `stageA/GATES_STAGE_A_1m.md`):", "", t13, "",
         "The pass line as it stands (copy `stageA/GATES_STAGE_A_2j.md`):", "", tpass,
         "", "n and the members for \"in\" (copy `stageA/GATES_STAGE_A_2q.md`):", "",
         trule, "", f"## Result: **{res['verdict']}**", "",
         "| member | (c, φ, h km, offset, L km) | worst entry | rms of Δ | measure | "
         "largest \\|ΔK\\|/K | cell | limit | within |", "|---|---|---|---|---|---|---|"
         "---|---|"]
    for lab in LABELS:
        e = ev[lab]
        for key, lim, w in (("own_layer", LIM_OWN, rows[lab]["own"]),
                            ("all_layers", LIM_ALL, rows[lab]["all"])):
            s = e[key]
            L.append(f"| {lab} | {tuple(e['member'])} | {e['worst_entry']:.3e} | "
                     f"{e['rms_entry']:.3e} | {key.replace('_', ' ')} | "
                     f"{s['max_abs_dKK']:.4%} | {E._fmt_cell(s['at'])} | {lim:g} | "
                     f"{'yes' if w else 'no'} |")
    L += ["", "Largest |ΔK|/K of every single layer:", ""]
    for lab in LABELS:
        L.append(f"- {lab}: " + ", ".join(f"{x:.2e}" for x in
                                          ev[lab]["max_per_layer"]))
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
    ap.add_argument("--sb", default=SB)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--l1", default=L1)
    ap.add_argument("--outdir", default=OUTDIR)
    a = ap.parse_args(argv)
    return cmd_inputs(a) if a.cmd == "inputs" else cmd_evaluate(a)


if __name__ == "__main__":
    sys.exit(main())
