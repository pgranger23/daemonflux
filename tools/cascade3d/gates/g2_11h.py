"""G2.11h: the size of one draw of the tables in the cells (stage B; one solve;
reported, no gate, no rule).

Binding text: the G2.11h block of ``$N3/c2/solver/stageA/GATES_STAGE_A_1t.md``
(quoted verbatim).  Plan: ``stageB/PHASE_B3_PLAN.md``, P1.

``inputs`` (no solve): member A of G2.11e (held-out index 113) and m(0, 0) on the
tables of draw 1 and of draw 2 (``sky_draws/d2/``) by the code of G2.11f
(``g2_11f.members_of_draw``); Δ = x_2 - x_1 = (m_2 - m_2(0, 0)) - (m_1 - m_1(0, 0))
in the registered measure at level 1 (v_0 drops out).  Controls: the rms of Δ against
``rms_x2_x1`` of the member in ``gates/G2.11f/G2.11f.json`` (both n, relative 1e-12;
G2.11f stored no vectors); x_1 against the stored draw-1 vectors (1e-12); the vector
of the carried forbidden shares against Δ (1e-12).  The deficit: Δf with never
weight 0 by ``family_b.mode_deficit``.  Writes ``stageB/b5/G2.11h/input_A.npz`` and
``inputs.json``, never overwritten.

``evaluate`` (after the solve ``caps_G211h/A/``): the checks and the two measures of
G2.11e (``g2_11e.evaluate_solve``: the sha256 of the input, the primal against
``caps_G29/level1``, control (i), the sum over the layers against all layers);
reported: the largest |ΔK|/K and its cell, the cells above 0.1% and 0.05%, the rms,
at all layers alike and at the member's own layer, every single layer, the ratio to
the rms of Δ; beside it member A of G2.11e at n = 51.  One result file
``gates/G2.11h/G2.11h.md`` + ``.json``, never overwritten.  No PASS or FAIL.

Usage::

    taskset -c 4-7 $PY tools/cascade3d/gates/g2_11h.py inputs
    taskset -c 0-3 $PY tools/cascade3d/gates/g2_11h.py evaluate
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

import g2_11e as E  # noqa: E402

N3 = os.environ.get("N3", "/home/pigrange/mc3d_work/runs/native3d")
S = os.path.join(N3, "c2", "solver")
COPY = os.path.join(S, "stageA", "GATES_STAGE_A_1t.md")
BASIS = os.path.join(S, "stageB", "b3", "basis.npz")
G211E = os.path.join(S, "gates", "G2.11e", "G2.11e.json")
G211F = os.path.join(S, "gates", "G2.11f", "G2.11f.json")
INDIR = os.path.join(S, "stageB", "b5", "G2.11h")
ROOT = os.path.join(S, "caps_G211h")
L1 = os.path.join(S, "caps_G29", "level1")
OUTDIR = os.path.join(S, "gates", "G2.11h")
DRAWS = os.path.join(S, "sky_draws")
INDEX = 113
TOL = 1e-12


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def gate_text(path=COPY):
    s = open(path).read()
    i = s.index("**G2.11h The size of one draw of the tables in the cells")
    j = s.index("**The sequence, fixed now.**", i)
    t = s[i:j].rstrip()
    if "no gate" not in t:
        raise SystemExit("the quoted text is not that of G2.11h")
    return t


def delta_of(F1, F2, vec):
    """Δ and its forbidden shares from the members (A, m00) of two draws: the rows
    of F1 and F2 are (member, m(0, 0)); vec maps forbidden shares to the
    registered vector (linear)."""
    df = (F2[0] - F2[1]) - (F1[0] - F1[1])
    x1 = vec(F1[0]) - vec(F1[1])
    x2 = vec(F2[0]) - vec(F2[1])
    return df, x1, x2, x2 - x1


def cmd_inputs(a):
    import boundary as B
    import family_b as FB
    import g2_11f as GF
    import g2_7

    p, js = (os.path.join(a.indir, x) for x in ("input_A.npz", "inputs.json"))
    for q in (p, js):
        if os.path.exists(q):
            print(f"{q} exists; never overwritten")
            return 2
    c0, w0 = os.times(), time.time()
    bz = np.load(a.basis)
    ho = [tuple(m) for m in json.loads(str(bz["members_held"]))]
    e = json.load(open(a.g211e))
    if list(ho[INDEX]) != e["members"]["A"]["member"] or \
            int(e["members"]["A"]["index"]) != INDEX:
        raise SystemExit("member 113 is not member A of G2.11e")
    f = json.load(open(a.g211f))
    if f.get("selection") is not None:
        raise SystemExit("G2.11f ran on a selection")
    bad = GF.check_tables(GF.read_nodes(GF.NODES), os.path.join(a.draws, "d2"),
                          GF.SEED_D2)
    if bad:
        raise SystemExit(f"draw 2: {bad[:5]}")
    ry, ks, ks_sha = g2_7.build_geometry()
    if ks_sha != str(bz["ks_sha256"]):
        raise SystemExit("the kernel set is not that of the basis")
    W1, b0 = FB.level1_weights(ks)

    def vec(x):
        return FB.vec(x, W1, b0)

    ms = [ho[INDEX], FB.M00]
    F1 = GF.members_of_draw(1, a.draws, ms, a.jobs)
    F2 = GF.members_of_draw(2, a.draws, ms, a.jobs)
    df, x1, x2, D = delta_of(F1, F2, vec)
    c_store = max(float(np.abs(vec(F1[0]) - bz["held_vectors"][INDEX]).max()),
                  float(np.abs(vec(F1[1]) - vec(bz["f00"])).max()))
    rms = float(np.sqrt(np.mean(D ** 2)))
    c_f = {n: abs(rms - f["ranks"][n]["per_member"]["rms_x2_x1"][INDEX])
           / f["ranks"][n]["per_member"]["rms_x2_x1"][INDEX] for n in ("26", "51")}
    c_carry = float(np.abs(vec(df) - D).max())
    ctrl = {"x1_vs_stored_draw1_max_abs": c_store,
            "rms_vs_G2.11f_rel": c_f, "carry_max_abs": c_carry}
    print(json.dumps(ctrl), flush=True)
    if c_store > TOL or max(c_f.values()) > TOL or c_carry > TOL:
        raise SystemExit(f"a control of the input fails: {ctrl}")
    cw = B.chain_weights(ry, B.line_nodes())
    Dc = FB.mode_deficit(df, 0.0, W1, b0, cw)
    m = ho[INDEX]
    info = {"label": "A", "n": 0, "member": list(m), "member_index": INDEX,
            "h_km": float(m[2]), "layer": E.layer_of_h(m[2]),
            "worst_entry": float(np.abs(D).max()), "rms": rms, "never_weight": 0.0,
            "controls": ctrl, "Dc_max_abs": float(np.abs(Dc).max()),
            "never_chains": int(np.sum(cw[4])), "ks_sha256": ks_sha,
            "basis_sha256": sha256(a.basis), "G2.11f_json_sha256": sha256(a.g211f),
            "seed_d2": GF.SEED_D2}
    os.makedirs(a.indir, exist_ok=True)
    np.savez(p, Dc=Dc, df=df, delta=D, x1=x1, x2=x2, info_json=json.dumps(info))
    info["file"] = p
    info["sha256"] = sha256(p)
    c1 = os.times()
    rec = {"inputs": {"A": info}, "command": " ".join(sys.argv),
           "script_sha256": sha256(os.path.abspath(__file__)),
           "cost": {"wall_s": time.time() - w0,
                    "cpu_s_main": sum(c1[:2]) - sum(c0[:2]),
                    "cpu_s_children": sum(c1[2:4]) - sum(c0[2:4])}}
    with open(js, "x") as fh:
        json.dump(rec, fh, indent=1)
    os.chmod(p, 0o444)
    os.chmod(js, 0o444)
    print(json.dumps({k: info[k] for k in ("worst_entry", "rms", "Dc_max_abs",
                                           "sha256")}))
    return 0


def render(res, text):
    import layers as LY

    ce = LY.COARSE_KM
    labs = [f"[{ce[k]:g}, {ce[k + 1]:g})" for k in range(len(ce) - 1)]
    e = res["A"]
    r51 = res["G2.11e_A_n51"]
    L = ["# G2.11h: the size of one draw of the tables in the cells (reported, no "
         "gate)", "", "## The text (copy `stageA/GATES_STAGE_A_1t.md`)", "", text, "",
         "## Result (reported; no PASS or FAIL)", "",
         f"Member A {tuple(e['member'])}; Δ = x_2 − x_1: worst entry "
         f"{e['worst_entry']:.3e}, rms per entry {e['rms_entry']:.3e} (units of B0).",
         "", "| measure | largest \\|ΔK\\|/K | cell | > 0.1% / > 0.05% | rms | "
         "/ rms of Δ | beside: G2.11e member A, n = 51 |",
         "|---|---|---|---|---|---|---|"]
    for key, name, ref in (("all_layers", "all layers alike", "all_layers"),
                           ("own_layer", f"own layer {labs[e['layer']]} km",
                            "own_layer")):
        s = e[key]
        L.append(f"| {name} | {s['max_abs_dKK']:.4%} | {E._fmt_cell(s['at'])} | "
                 f"{s['n_above_1e-3']} / {s['n_above_5e-4']} | {s['rms']:.2e} | "
                 f"{s['ratio_to_rms']:.2f} | {r51[ref]['max_abs_dKK']:.4%} "
                 f"({r51[ref]['n_above_1e-3']} cells > 0.1%; ratio "
                 f"{r51[ref]['ratio_to_rms']:.2f}) |")
    L += ["", "Largest |ΔK|/K of every single layer (km; both branches):", "",
          "| " + " | ".join(labs) + " |", "|" + "---|" * len(labs),
          "| " + " | ".join(f"{x:.2e}" for x in e["max_per_layer"]) + " |", ""]
    for k2, lab in (("species", "species (nue, antinue, numu, antinumu)"),
                    ("band", "band"), ("row", "row (cos Z)")):
        L += [f"Largest |ΔK|/K per {lab}:", ""]
        for m in ("all_layers", "own_layer"):
            L.append(f"- {m.replace('_', ' ')}: " + ", ".join(
                f"{x:.2e}" for x in e[m][f"max_per_{k2}"]))
        L.append("")
    pr = max(x["primal_max_rel"] for x in e["files"])
    bb = all(x["primal_bit_for_bit"] for x in e["files"])
    ci = max(x["control_i"] for x in e["files"])
    L += ["Checks:", "",
          f"- primal {'bit for bit' if bb else f'max rel {pr:.1e}'} against "
          "caps_G29/level1; control (i) " + f"{ci:.1e}; the sum over the layers "
          f"against all layers in the cells {e['sum_of_layers_vs_all']:.1e}",
          f"- input `{e['deficit_file']}` sha256 {e['deficit_sha256']}; controls of "
          f"the input {json.dumps(res['input_controls'])}", "",
          "Command:", "", f"    {res['command']}", "",
          f"Script sha256: {res['script_sha256']}", ""]
    return "\n".join(L)


def cmd_evaluate(a):
    md, js = (os.path.join(a.outdir, "G2.11h" + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            print(f"{p} exists; the result file is written once")
            return 2
    text = gate_text(a.copy)
    rec = json.load(open(os.path.join(a.indir, "inputs.json")))
    info = dict(rec["inputs"]["A"])
    fz = E.frozen_state(a.l1)
    ks = E.load_ks()
    ev = E.evaluate_solve(os.path.join(a.root, "A"), info, fz, ks)
    e11 = json.load(open(a.g211e))
    res = {"gate": "G2.11h", "reported": True, "A": ev,
           "input_controls": info["controls"],
           "G2.11e_A_n51": {k: e11["ranks"]["51"]["A"][k]
                            for k in ("all_layers", "own_layer", "rms_entry",
                                      "worst_entry")},
           "inputs_json_sha256": sha256(os.path.join(a.indir, "inputs.json")),
           "command": " ".join(sys.argv),
           "script_sha256": sha256(os.path.abspath(__file__)),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = render(res, text)
    os.makedirs(a.outdir, exist_ok=True)
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1)
    with open(md, "x") as fh:
        fh.write(out)
    print(out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("inputs", "evaluate"))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--basis", default=BASIS)
    ap.add_argument("--g211e", default=G211E)
    ap.add_argument("--g211f", default=G211F)
    ap.add_argument("--draws", default=DRAWS)
    ap.add_argument("--indir", default=INDIR)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--l1", default=L1)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--copy", default=COPY)
    a = ap.parse_args(argv)
    return cmd_inputs(a) if a.cmd == "inputs" else cmd_evaluate(a)


if __name__ == "__main__":
    sys.exit(main())
