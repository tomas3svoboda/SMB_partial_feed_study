"""Numba kernels of the station model (copied unchanged from the working code; only the call of step_ldf in _run lost its
module prefix).

step_ldf  one time step of one column: equilibrium-dispersive model with a linear driving force (Crank-Nicolson in time and
          for the solid phase, central differences, Danckwerts inlet), isotherm q* = H c / (1 + b.c) + lam c + two Hill terms
          (the Hill terms are negligible in the models of the paper). Newton iteration, exact 2 x 2 block-tridiagonal solve.
_fix      a line of n mixed cells (trapezoidal rule, mass-conserving for any time step sequence).
_run      the four-column ring over a sequence of time steps until the next switch: zone I inlet (recycle or water), the lines
          behind the eluent tee, zone II and zone IV pumps, the cells that turn with each column (inlet and outlet fittings),
          the lines fixed behind each zone, the feed node, and the outlets (extract, raffinate, zone IV).
"""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _hill(x, K, n):
    xp = x if x > 0.0 else 0.0
    u = xp / K
    if n == 2.0:                                   # JF/M12 case: avoid pow
        un = u * u
        d = 1.0 + un
        h = un / d
        h1 = 2.0 * u / (K * d * d) if x >= 0.0 else 0.0
        return xp, h, h1
    un = u ** n
    h = un / (1.0 + un)
    h1 = n * u ** (n - 1.0) / (K * (1.0 + un) ** 2) if x >= 0.0 else 0.0
    return xp, h, h1


@njit(cache=True, fastmath=True)
def _q(c0, c1, H, b, lam, gc, mc, out):
    den = 1.0 + c0 * b[0] + c1 * b[1]
    g, hg, _ = _hill(c0, gc[1], gc[2])
    m, hm, _ = _hill(c1, mc[1], mc[2])
    out[0] = H[0] * c0 / den + lam[0] * c0 + gc[0] * g * hg
    out[1] = H[1] * c1 / den + lam[1] * c1 + mc[0] * m * hm


@njit(cache=True, fastmath=True)
def _qdq(c0, c1, H, b, lam, gc, mc, out, J):
    den = 1.0 + c0 * b[0] + c1 * b[1]
    iden = 1.0 / den
    g, hg, hg1 = _hill(c0, gc[1], gc[2])
    m, hm, hm1 = _hill(c1, mc[1], mc[2])
    out[0] = H[0] * c0 * iden + lam[0] * c0 + gc[0] * g * hg
    out[1] = H[1] * c1 * iden + lam[1] * c1 + mc[0] * m * hm
    i2 = iden * iden
    J[0, 0] = H[0] * iden - H[0] * c0 * b[0] * i2 + lam[0] + gc[0] * (hg + g * hg1)
    J[0, 1] = -H[0] * c0 * b[1] * i2
    J[1, 0] = -H[1] * c1 * b[0] * i2
    J[1, 1] = H[1] * iden - H[1] * c1 * b[1] * i2 + lam[1] + mc[0] * (hm + m * hm1)


@njit(cache=True, fastmath=True)
def _Ac(c, cin, lo, di, up, src0, r):
    N = c.shape[0]
    for i in range(N):
        for k in range(2):
            v = di[i, k] * c[i, k]
            if i > 0:
                v += lo[i, k] * c[i - 1, k]
            if i < N - 1:
                v += up[i, k] * c[i + 1, k]
            r[i, k] = v
    for k in range(2):
        r[0, k] += src0[k] * cin[k]


@njit(cache=True, fastmath=True)
def step_ldf(c0, qs, cin_new, cin_old, lo, di, up, src0, eps, dt, km, H, b, lam, gc, mc, tol, max_iter,
             thc=0.5, thq=0.5, chord=False):
    """thc: theta of transport (0.5 = CN), thq: theta of LDF (0.5 = CN, 1 = backward Euler, L-stable),
    chord: factorise the Newton matrix once per step (simplified Newton). Defaults = original scheme."""
    N = c0.shape[0]
    kd = km * dt
    th = thq * kd / (1.0 + thq * kd)
    qfix = np.empty((N, 2)); S0 = np.empty((N, 2)); qv = np.empty(2)
    for i in range(N):
        _q(c0[i, 0], c0[i, 1], H, b, lam, gc, mc, qv)
        for k in range(2):
            qfix[i, k] = (qs[i, k] * (1.0 - (1.0 - thq) * kd[k]) + (1.0 - thq) * kd[k] * qv[k]) / (1.0 + thq * kd[k])
            S0[i, k] = eps * c0[i, k] + (1.0 - eps) * qs[i, k]
    rhs_old = np.empty((N, 2)); _Ac(c0, cin_old, lo, di, up, src0, rhs_old)
    c = c0.copy(); rn = np.empty((N, 2)); F = np.empty((N, 2))
    Dp = np.empty((N, 2, 2)); Dinv = np.empty((N, 2, 2)); Mb = np.zeros((N, 2, 2))
    rp = np.empty((N, 2)); Jq = np.empty((2, 2)); dc = np.empty((N, 2))
    nit = 0
    for it in range(max_iter):
        nit += 1
        _Ac(c, cin_new, lo, di, up, src0, rn)
        refac = (it == 0) or (not chord)
        for i in range(N):
            _qdq(c[i, 0], c[i, 1], H, b, lam, gc, mc, qv, Jq)
            for s in range(2):
                F[i, s] = (eps * c[i, s] + (1.0 - eps) * (qfix[i, s] + th[s] * qv[s]) - S0[i, s]) / dt                     - eps * (thc * rn[i, s] + (1.0 - thc) * rhs_old[i, s])
                if refac:
                    for r in range(2):
                        Dp[i, s, r] = (1.0 - eps) * th[s] * Jq[s, r] / dt
                    Dp[i, s, s] += eps / dt - thc * eps * di[i, s]
            rp[i, 0] = -F[i, 0]; rp[i, 1] = -F[i, 1]
        if refac:                                   # block-LU: Dinv = reduced diagonal block inverses, Mb = multipliers
            for i in range(N):
                if i > 0:
                    l0, l1 = -thc * eps * lo[i, 0], -thc * eps * lo[i, 1]
                    u0, u1 = -thc * eps * up[i - 1, 0], -thc * eps * up[i - 1, 1]
                    m00, m01 = l0 * Dinv[i - 1, 0, 0], l0 * Dinv[i - 1, 0, 1]
                    m10, m11 = l1 * Dinv[i - 1, 1, 0], l1 * Dinv[i - 1, 1, 1]
                    Mb[i, 0, 0] = m00; Mb[i, 0, 1] = m01; Mb[i, 1, 0] = m10; Mb[i, 1, 1] = m11
                    Dp[i, 0, 0] -= m00 * u0; Dp[i, 0, 1] -= m01 * u1
                    Dp[i, 1, 0] -= m10 * u0; Dp[i, 1, 1] -= m11 * u1
                d00, d01, d10, d11 = Dp[i, 0, 0], Dp[i, 0, 1], Dp[i, 1, 0], Dp[i, 1, 1]
                det = d00 * d11 - d01 * d10
                Dinv[i, 0, 0] = d11 / det; Dinv[i, 0, 1] = -d01 / det
                Dinv[i, 1, 0] = -d10 / det; Dinv[i, 1, 1] = d00 / det
        for i in range(1, N):
            r0, r1 = rp[i - 1, 0], rp[i - 1, 1]
            rp[i, 0] -= Mb[i, 0, 0] * r0 + Mb[i, 0, 1] * r1
            rp[i, 1] -= Mb[i, 1, 0] * r0 + Mb[i, 1, 1] * r1
        for i in range(N - 1, -1, -1):
            r0, r1 = rp[i, 0], rp[i, 1]
            if i < N - 1:
                r0 += thc * eps * up[i, 0] * dc[i + 1, 0]
                r1 += thc * eps * up[i, 1] * dc[i + 1, 1]
            dc[i, 0] = Dinv[i, 0, 0] * r0 + Dinv[i, 0, 1] * r1
            dc[i, 1] = Dinv[i, 1, 0] * r0 + Dinv[i, 1, 1] * r1
        dmax = 0.0; cmax = 0.0
        for i in range(N):
            for k in range(2):
                c[i, k] += dc[i, k]
                if abs(dc[i, k]) > dmax:
                    dmax = abs(dc[i, k])
                if abs(c[i, k]) > cmax:
                    cmax = abs(c[i, k])
        if dmax < tol * (1.0 + cmax):
            break
    qs_new = np.empty((N, 2))
    for i in range(N):
        _q(c[i, 0], c[i, 1], H, b, lam, gc, mc, qv)
        for k in range(2):
            qs_new[i, k] = qfix[i, k] + th[k] * qv[k]
    return c, qs_new, nit


@njit(cache=True, fastmath=True)
def _fix(T, V, c, q, dt, cl, has_cl):
    """var_dt._fix_cn: zone-fixed CN tank line. cl/has_cl = remembered previous inlet (state)."""
    if V <= 0.0:
        return c.copy()
    nt = T.shape[0]
    cin_old = cl.copy() if has_cl[0] else c.copy()
    cl[0] = c[0]; cl[1] = c[1]; has_cl[0] = True
    a = 0.5 * q * dt / 60.0 / (V / nt)
    cc = c.copy()
    for i in range(nt):
        o0, o1 = T[i, 0], T[i, 1]
        T[i, 0] = (o0 * (1.0 - a) + a * (cin_old[0] + cc[0])) / (1.0 + a)
        T[i, 1] = (o1 * (1.0 - a) + a * (cin_old[1] + cc[1])) / (1.0 + a)
        cin_old[0] = o0; cin_old[1] = o1
        cc[0] = T[i, 0]; cc[1] = T[i, 1]
    return cc


@njit(cache=True, fastmath=True)
def _run(C, QS, LO, DI, UP, SRC0, EPS, KM, H, B, LAM, GC, MC, order, Qz, QF, cF, closed,
         V2, V4, F2, F4, CL2, H2, CL4, H4, CINP, dts, countdown, tol, maxit, thq, chord, out, nit, V1, V0, F1, F0, CL1, H1, CL0, H0, copen, VDO, VDN, DO, CLO, HO, DN, CLN, HN, VZ, ZF, CLZ, HZ, RC):
    """Advance len(dts) steps or until the switch (countdown <= 1e-6). Returns (steps done, countdown, switched)."""
    N = C.shape[1]
    QI, QII, QIII, QIV = Qz[0], Qz[1], Qz[2], Qz[3]
    n = dts.shape[0]
    for i in range(n):
        dt = dts[i]
        jIV = order[3]
        cin = np.empty(2)
        if closed and countdown > copen:
            cin[0] = RC[0]; cin[1] = RC[1]
            cin = _fix(F1, V1, cin, QIV, dt, CL1, H1)
            cin = cin * (QIV / QI)
        else:
            cin[0] = 0.0; cin[1] = 0.0
        cin = _fix(F0, V0, cin, QI, dt, CL0, H0)
        for z in range(4):
            if z == 1:
                cin = _fix(F2, V2, cin, QII, dt, CL2, H2)
            if z == 2:
                c2 = np.empty(2)
                c2[0] = (QII * cin[0] + QF * cF[0]) / QIII; c2[1] = (QII * cin[1] + QF * cF[1]) / QIII
                cin = c2
            if z == 3:
                cin = _fix(F4, V4, cin, QIV, dt, CL4, H4)
            j = order[z]
            cin = _fix(DN[j], VDN, cin, Qz[z], dt, CLN[j], HN[j])
            cn, qn, it = step_ldf(C[j], QS[j], cin, CINP[z], LO[j], DI[j], UP[j], SRC0[j], EPS[j], dt, KM[j],
                                     H[j], B[j], LAM[j], GC[j], MC[j], tol, maxit, 0.5, thq, chord)
            C[j] = cn; QS[j] = qn
            nit[0] += it; nit[1] += 1
            CINP[z, 0] = cin[0]; CINP[z, 1] = cin[1]
            cout = np.empty(2); cout[0] = cn[N - 1, 0]; cout[1] = cn[N - 1, 1]
            cout = _fix(DO[j], VDO, cout, Qz[z], dt, CLO[j], HO[j])
            cout = _fix(ZF[z], VZ[z], cout, Qz[z], dt, CLZ[z], HZ[z])
            if z == 0:
                out[i, 0] = cout[0]; out[i, 1] = cout[1]
            elif z == 2:
                out[i, 2] = cout[0]; out[i, 3] = cout[1]
            elif z == 3:
                out[i, 4] = cout[0]; out[i, 5] = cout[1]
                RC[0] = cout[0]; RC[1] = cout[1]
            cin = cout
        countdown -= dt
        if countdown <= 1e-6:
            return i + 1, countdown, True
    return n, countdown, False
