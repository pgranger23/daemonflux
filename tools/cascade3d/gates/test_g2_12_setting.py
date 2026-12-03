"""Tests of ``g2_12_setting.py`` (order S, S4; no solve): with the bilinear reading the
partial-sum cells are those of ``g2_12.py`` bit for bit on the first block (n = 7;
the gate itself needs n >= 11), the cubic reading differs, the measure and the
refusals; the whole script on a synthetic case of n = 11.

Run: ``PYTHONDONTWRITEBYTECODE=1 $PY -m pytest tools/cascade3d/gates/
test_g2_12_setting.py -q -p no:cacheprovider --basetemp=...``
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import b_common as BC  # noqa: E402
import g2_12_setting as GS  # noqa: E402

HAVE7 = all(os.path.exists(os.path.join(BC.SOLVES, f"vec_{j:02d}", "tangents_b4.npz"))
            for j in range(7))


@pytest.mark.skipif(not HAVE7, reason="no first block")
def test_bilinear_reading_gives_the_cells_of_g2_12():
    import assemble_local as AL

    n = 7
    I0, mu0, sv, lat, ks = BC.inputs(n, 1)
    # g2_12.py's own construction of the partial sums
    base, parts = AL.iaz_parts(I0, mu0, sv, lat, n, "coarse")
    cum = base + np.cumsum(parts, axis=0)
    ref = {k: AL.cells_from(mu0, cum[k - 1], ks) for k in range(1, n + 1)}
    got = GS.partial_cells(I0, mu0, sv, lat, ks, n, "bilinear")
    assert all(np.array_equal(ref[k], got[k]) for k in ref)
    cub = GS.partial_cells(I0, mu0, sv, lat, ks, n, "catmull_rom")
    d = max(float(np.max(np.abs(cub[k] / ref[k] - 1))) for k in ref)
    assert 1e-6 < d < 5e-3          # the readings differ, by about 0.1% at n = 7


def test_measure_and_refusals(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    base = rng.uniform(1, 2, (4, 3, 3, 2))
    # partial sums converging: vector k adds 1e-3 / k^2 of the base
    cells = {k: base * (1 + sum(1e-3 / j ** 2 for j in range(1, k)))
             for k in range(1, 12)}
    single, blocks, (m1, _a1, _r1), (m2, _a2, _r2) = GS.measure(cells, 11)
    assert len(single) == 10 and [b["to"] for b in blocks] == [10]
    assert m1 == pytest.approx(cells[11].flat[0] / cells[6].flat[0] - 1)
    assert m2 == pytest.approx(cells[6].flat[0] / cells[1].flat[0] - 1)
    with pytest.raises(SystemExit):
        GS.main(["--n", "7", "--outdir", str(tmp_path)])        # n >= 11
    monkeypatch.setattr(GS.BC, "inputs", lambda *a, **k: (None,) * 5)
    monkeypatch.setattr(GS, "partial_cells", lambda *a: cells)
    monkeypatch.setattr(GS.G12, "gate_text", lambda: "G2.12 text")
    assert GS.main(["--n", "11", "--outdir", str(tmp_path)]) == 1   # 2.6e-4/1.4e-3
    assert os.path.exists(tmp_path / "G2.12_n11_setting.md")
    md = open(tmp_path / "G2.12_n11_setting.md").read()
    assert "catmull_rom" in md and "G2.12 text" in md
    with pytest.raises(SystemExit):
        GS.main(["--n", "11", "--outdir", str(tmp_path)])       # never overwritten
    assert GS.main(["--n", "11", "--outdir", str(tmp_path), "--reading",
                    "bilinear"]) == 1
    assert os.path.exists(tmp_path / "G2.12_n11_reading_bilinear.json")
