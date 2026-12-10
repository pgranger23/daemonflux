"""``family.offset_point`` on the vertical (order AD): a move up or down the vertical
line (c = 1) stays on the same vertical, at h + L or h - L, with the frame not turned,
whatever phi; off the vertical the result is the one of the formula before the
correction (written out here), bit for bit."""

import numpy as np

import boundary as B
import family as F


def _old(rh, h_km, phi_deg, c, offset, L_km):
    R = F.R_E_KM
    up, north, east = (v[0] for v in B.local_frame(rh[None]))
    zh = np.arcsin(np.sqrt(max(1 - c * c, 0.0)) * R / (R + h_km))
    u = B.arrival_velocity(up, north, east, np.array(np.cos(zh)), np.array(phi_deg))
    x = (R + h_km) * rh + (-1.0 if offset == "up" else 1.0) * L_km * u
    r2 = np.linalg.norm(x)
    rh2 = x / r2
    up2, n2, e2 = (v[0] for v in B.local_frame(rh2[None]))
    az2 = np.degrees(np.arctan2(-u @ e2, -u @ n2))
    return rh2, float(r2 - R), float(F.transport_rotation_deg(phi_deg, az2))


def test_vertical_unturned():
    rh = B.pos_from_xy(0.0, 0.0)[0]
    for phi in (0.0, 60.0, 200.0):
        for o, sgn in (("up", 1.0), ("down", -1.0)):
            p, h2, rot = F.offset_point(rh, 30.0, phi, 1.0, o, 25.0)
            assert rot == 0.0
            assert abs(h2 - (30.0 + sgn * 25.0)) < 1e-9
            assert np.max(np.abs(p - rh)) < 1e-12


def test_off_vertical_unchanged():
    rh = B.pos_from_xy(1.5, -2.0)[0]
    for c in (0.0, 0.1, 0.3, 0.9):
        for phi in (0.0, 75.0, 300.0):
            for o in ("up", "down"):
                try:
                    want = _old(rh, 30.0, phi, c, o, 25.0)
                except ValueError:
                    continue
                if want[1] < 0:
                    continue
                got = F.offset_point(rh, 30.0, phi, c, o, 25.0)
                assert np.array_equal(got[0], want[0])
                assert got[1] == want[1] and got[2] == want[2]
