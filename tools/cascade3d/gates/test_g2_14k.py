"""Tests of the script of the reading of k (order U, U4; no solve): the rule, the
refusals, the quote, and the preview at n = 7 that must give the cells "in" of the
preview of G2.14 of order S (2.776% at [0, 4, 0, 11] against the tables).

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/test_g2_14k.py
-q -p no:cacheprovider --basetemp=...``
"""

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import b_common as BC  # noqa: E402
import g2_14k as G  # noqa: E402

HAVE_U3 = all(os.path.exists(os.path.join(G.B10, f"lattice_k_{c}_part04of05.npz"))
              for c in ("in", "table"))
HAVE7 = all(os.path.exists(os.path.join(BC.SOLVES, f"vec_{j:02d}", "tangents_b4.npz"))
            for j in range(7))


def test_rule():
    assert G.rule([2e-3]) is None
    assert G.rule([2e-3, 9e-4]) is None
    assert G.rule([2e-3, 9e-4, 1e-3]) == 3            # 0.1% exactly: within
    assert G.rule([9e-4, 8e-4]) == 2
    assert G.rule([9e-4, 2e-3, 9e-4, 9e-4]) == 4
    assert G.rule([1e-3 * (1 + 1e-12), 1e-3, 1e-3]) == 3


def test_quote():
    if not os.path.exists(G.COPY):
        pytest.skip("copy not available")
    t = G.reading_text()
    assert t.startswith("**The reading of k for G2.14") and "Decisions of" not in t


def test_refusals(tmp_path):
    out = tmp_path / "out"
    os.makedirs(out)
    (out / "G2.14_k_b01.md").write_text("x")
    assert G.main(["--blocks", "1", "--outdir", str(out)]) == 2
    with pytest.raises(SystemExit):
        G.main(["--blocks", "7", "--outdir", str(out)])
    with pytest.raises(SystemExit):
        G.main(["--outdir", str(out)])
    with pytest.raises(SystemExit, match="extra mode 1 is not solved|not solved"):
        G.main(["--blocks", "1", "--outdir", str(tmp_path / "o2"), "--solves-in",
                str(tmp_path / "none")])


@pytest.mark.skipif(not (HAVE_U3 and HAVE7), reason="no lattices of U3 or no block")
def test_preview_n07_gives_the_preview_of_order_S(tmp_path):
    assert G.main(["--preview-n07", "--preview-outdir", str(tmp_path)]) == 0
    r = json.load(open(tmp_path / "G2.14k_n07_preview.json"))
    mv = r["in_vs_tables"]
    assert abs(mv["max"] - 2.776e-2) < 5e-6 and mv["at"] == [0, 4, 0, 11]
    assert mv["n_above_5e-3"] == 929
