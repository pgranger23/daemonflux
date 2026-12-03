"""Interpolations of the lattice of coefficients (stage B, order R3).

- ``bilinear``: the scheme's (``assemble_local.interp_u``): linear in s, periodic
  linear in phi, at an exact lattice altitude.
- ``catmull_rom``: a cubic of local support (Catmull-Rom; third order on a uniform
  grid): periodic in phi; in s the points beyond the ends are linear extrapolations
  (U[-1] = 2 U[0] - U[1], U[n] = 2 U[n-1] - U[n-2]).
Both return the coefficient vector at (s, phi) for the altitude index k, and a
``coef(lat, hl, kind)`` gives the function ``ucoef(l, s, phi)`` of
``assemble_coef.iaz_parts``.
"""

import numpy as np


def _cr_weights(t):
    t2, t3 = t * t, t * t * t
    return np.array([(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2,
                     (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2])


def _k_of(lat, h):
    hh = lat[2]
    k = int(np.argmin(np.abs(hh - h)))
    if abs(hh[k] - h) > 1e-6:
        raise SystemExit(f"altitude {h} is not a lattice node")
    return k


def bilinear(lat, s_q, phi_q, k):
    s, phi, _hh, U = lat
    i = int(np.clip(np.searchsorted(s, s_q) - 1, 0, s.size - 2))
    ts = (s_q - s[i]) / (s[i + 1] - s[i])
    dphi = phi[1] - phi[0]
    jf = (phi_q % 360.0) / dphi
    j0 = int(np.floor(jf)) % phi.size
    j1 = (j0 + 1) % phi.size
    tp = jf - np.floor(jf)
    return ((1 - ts) * ((1 - tp) * U[i, j0, k] + tp * U[i, j1, k])
            + ts * ((1 - tp) * U[i + 1, j0, k] + tp * U[i + 1, j1, k]))


def catmull_rom(lat, s_q, phi_q, k):
    s, phi, _hh, U = lat
    ns, nphi = s.size, phi.size
    i = int(np.clip(np.searchsorted(s, s_q) - 1, 0, ns - 2))
    ts = (s_q - s[i]) / (s[i + 1] - s[i])
    dphi = phi[1] - phi[0]
    jf = (phi_q % 360.0) / dphi
    j0 = int(np.floor(jf)) % nphi
    tp = jf - np.floor(jf)
    ws, wp = _cr_weights(ts), _cr_weights(tp)

    def row(ii):
        if ii < 0:
            return 2 * row(0) - row(1)
        if ii > ns - 1:
            return 2 * row(ns - 1) - row(ns - 2)
        return sum(wp[q] * U[ii, (j0 - 1 + q) % nphi, k] for q in range(4))
    return sum(ws[q] * row(i - 1 + q) for q in range(4))


def coef(lat, hl, kind="bilinear"):
    f = {"bilinear": bilinear, "catmull_rom": catmull_rom}[kind]
    ks = [_k_of(lat, h) for h in hl]

    def u(l, s, phi):
        return f(lat, s, phi, ks[l])
    return u
