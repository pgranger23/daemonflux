"""Shared output of the stage-B gate scripts written in order Q (G2.13(a), G2.4(c),
the preview of the partial sums): a gate run writes its one result file into
``gates/<name>/`` with a verdict; a preview (``--preview``) writes into
``stageB/preview_n<NN>/``, says "preview" in its title, shows the gate's limit beside
its numbers, gives no verdict, and quotes the sha256 of the script.  Neither ever
overwrites a file.
"""

import hashlib
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import b_common as BC  # noqa: E402

GATES = os.path.join(BC.S, "gates")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def out_paths(name, n, preview, outdir=None):
    """(md, json) of a gate result or of a preview; refuses existing files."""
    if outdir is None:
        outdir = (os.path.join(BC.S, "stageB", f"preview_n{n:02d}") if preview
                  else os.path.join(GATES, name))
    stem = f"{name}_n{n:02d}" + ("_preview" if preview else "")
    md, js = (os.path.join(outdir, stem + s) for s in (".md", ".json"))
    for p in (md, js):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists; never overwritten")
    if preview and os.path.realpath(outdir).startswith(os.path.realpath(GATES)):
        raise SystemExit("a preview never writes into gates/")
    return md, js


def write(md, js, res, lines):
    os.makedirs(os.path.dirname(md), exist_ok=True)
    with open(js, "x") as fh:
        json.dump(res, fh, indent=1)
    with open(md, "x") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def header(title, script, preview, n, text=None):
    """The first lines: title (with "preview"), the script's sha256, the quote."""
    L = [f"# {title}" + (f" — PREVIEW at n = {n} (no gate, no verdict)"
                         if preview else f" (n = {n})"), "",
         f"Script `{os.path.basename(script)}` sha256 {sha256(script)}.", ""]
    if preview:
        L += ["A preview is no run of the gate: seven vectors are not the converged "
              "sum; it shows the order of a number. The gate's limit is shown beside "
              "the numbers; no PASS or FAIL is given.", ""]
    if text:
        L += ["Gate text (copy `stageA/GATES_STAGE_A_1m.md`):", "", text, ""]
    return L


def gate_text(start, end, path=None):
    path = path or os.path.join(BC.S, "stageA", "GATES_STAGE_A_1m.md")
    s = open(path).read()
    i = s.index(start)
    j = s.index(end, i)
    return s[i:j].rstrip()


def move(a, b):
    """|a/b - 1|: largest, cell, counts and pattern."""
    m, at, r = BC.rel_move(a, b)
    return {"max": m, "at": at, "n_above_1e-3": int((r > 1e-3).sum()),
            "n_above_5e-4": int((r > 5e-4).sum()),
            "n_above_5e-3": int((r > 5e-3).sum()), **BC.pattern(r)}


def fmt(m, limit=None):
    s = f"{m['max']:.3e} at {m['at']}"
    if limit is not None:
        s += f" (limit {limit:g})"
    return s
