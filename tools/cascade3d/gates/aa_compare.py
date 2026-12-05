"""Order AA, the tests by comparison: every number of a reference result file found
again in a new one (numeric leaves at the same key path; the keys of the script's
identity and command are skipped).

``files REF NEW``: the largest absolute and relative difference over the leaves both
hold, the count, and the leaves of REF missing in NEW.
``g214 REF_K NEW``: the measure "in against the tables" of a reading file
(``in_vs_tables_same_modes``) against ``by_branch_vs_convention`` of a G2.14 preview.
``g212 REF NEW``: the block moves of a reading file (``block_moves``) against the
cubic blocks of a G2.12 "in" preview.
"""

import json
import sys

SKIP = {"script_sha256", "loader_sha256", "command", "solve_dirs", "preview",
        "name", "time"}


def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in SKIP:
                continue
            yield from leaves(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, path + (i,))
    elif isinstance(x, bool) or x is None or isinstance(x, str):
        yield path, x
    elif isinstance(x, (int, float)):
        yield path, float(x)


def compare(ref, new):
    a, b = dict(leaves(ref)), dict(leaves(new))
    dabs = drel = 0.0
    worst = None
    n = 0
    missing = [p for p in a if p not in b]
    for p, v in a.items():
        if p not in b:
            continue
        w = b[p]
        n += 1
        if isinstance(v, float) and isinstance(w, float):
            d = abs(v - w)
            r = d / abs(v) if v != 0 else (0.0 if d == 0 else float("inf"))
            if d > dabs:
                dabs, worst = d, p
            drel = max(drel, r)
        elif v != w:
            return {"equal": False, "first_unequal": [str(q) for q in p],
                    "ref": v, "new": w}
    return {"equal_nonnumeric": True, "leaves_compared": n, "max_abs_diff": dabs,
            "max_rel_diff": drel, "worst_leaf": [str(q) for q in worst] if worst
            else None, "missing_in_new": len(missing)}


def main(argv):
    cmd, r, nw = argv[1], json.load(open(argv[2])), json.load(open(argv[3]))
    if cmd == "files":
        out = compare(r, nw)
    elif cmd == "g214":
        out = compare(r["in_vs_tables_same_modes"], nw["by_branch_vs_convention"])
        out["ref_max"] = r["in_vs_tables_same_modes"]["max"]
        out["new_max"] = nw["by_branch_vs_convention"]["max"]
    elif cmd == "g212":
        rb = r["block_moves"]
        nb = nw["cubic"]["blocks"]
        out = {"pairs": []}
        for x, y in zip(rb, nb):
            c = compare({k: v for k, v in x.items() if k not in ("block", "modes")},
                        {k: v for k, v in y.items() if k not in ("from", "to")})
            out["pairs"].append({"block": x["block"], "ref_max": x["max"],
                                 "new_max": y["max"], **c})
    else:
        raise SystemExit("files | g214 | g212")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
