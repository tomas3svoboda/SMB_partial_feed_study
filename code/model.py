"""Station model: four-column SMB with extra-column volumes (KNAUER CSEP C9116, galactose/mannose on an anion-exchange resin).

Columns: equilibrium-dispersive model (local equilibrium; the kernel reaches it through a fast linear driving force, km 1000 1/s),
D = u L / Bo + Di, Danckwerts inlet, central differences on Nx nodes, Crank-Nicolson in time (kernels.step_ldf). Isotherm per
column j and sugar i:
    q*_i = lam_ij c_i + H_ij c_i / (1 + b_Gj c_G + b_Mj c_M) + Hill term,
    lam_ij = a_i R_j,  H_ij = s_i R_j,  b_ij = H_ij / qsat.
Column inequality (v1.1.0, parameter sets with e0..e3): one isotherm for all columns (R_j = 1) and an external porosity per column,
eps_j = EPS + e_i (i = RPERM[j], sum of e_i = 0), i.e. the packing differs, the resin does not. Older sets (c0..c3, v1.0.0):
R_j = adsorbent volume of column j relative to the mean (2025 pulses x c_i), one porosity EPS.
In the linear paper model s_i -> 1e-9 x the base value, so only lam remains (the Hill terms of the base model are < 1e-5).
Ring: zone I inlet = zone IV outlet (closed loop) or water (open loop); feed node before zone III; extract = zone I outlet,
raffinate = zone III outlet. Extra-column volumes (each a line of mixed cells):
    V2, V4   zone II and zone IV pump lines (4 cells, fixed to the zone)
    VDN, VDO inlet and outlet fittings of each column (3 cells each, turn with the column)
    VE, V23, VR, V1  lines behind zones I, II, III, IV (5 cells each, fixed to the zone); V0 behind the eluent tee (2 cells).
Time steps within a period grow geometrically from dt0 to dtmax (factor r) and sum exactly to t* (schedule).

Units: flows mL/min, t* min, volumes mL, concentrations g/L.
"""
import math
import numpy as np
from kernels import step_ldf, _run

L_COL, D_COL, EPS, DI = 313.0, 10.0, 0.376, 7e-4     # bed length [mm] (mean measured bed height, 309-319 mm), diameter [mm],
                                                     # mean external porosity, molecular diffusion [mm2/s]
L_COL_V1 = 305.0                                     # bed length of the v1.0.0 parameter sets (column factors c0..c3)
NX = 187                                             # nodes per column
NT = 4                                               # mixed cells of each pump line (V2, V4)
POS0 = (3, 0, 1, 2)                                  # physical column (model index) in zones I..IV at t = 0
TOL, MAXIT, THQ = 1e-7, 8, 0.5                       # Newton tolerance and iteration cap, theta of the LDF (Crank-Nicolson)
NHILL = 2.0
VARDT = (1.0, 6.0, 1.12)                             # time steps dt0 [s], dtmax [s], growth factor: all simulations
VARDT_WARM = (0.25, 2.0, 1.1)                        # finer steps used for the warm start (warm_state)
PF = dict(t="QE", m=[1., 2., 3., 4.], edges=[0., .25, .5, .75, 1.])   # feed changes at the quarters of the period (partial feed)
ECV = ("VDO", "VDN", "VE", "V23", "VR", "V1", "V0")


# ------------------------------------------------------------------------------------------------------------- columns
class Column:
    def __init__(self, H, b, lam, Bo, km, gc, mc):
        self.L, self.d, self.eps, self.Di = L_COL, D_COL, EPS, DI
        self.H = np.asarray(H, float); self.b = np.asarray(b, float)
        self.Bo = np.broadcast_to(np.asarray(Bo, float), (2,)).copy()
        self.km = np.asarray(km, float).reshape(2)
        self.lam = np.broadcast_to(np.asarray(lam, float), (2,)).copy()
        self.gc = np.asarray(gc, float); self.mc = np.asarray(mc, float)       # Hill terms (dH, K, n) of galactose / mannose
        self.c = None; self.qs = None
        self.qref = None        # None: Bo independent of the flow (all estimates); a flow [mL/min]: Bo x qref / flow (plate height ~ velocity)

    def init(self, flow, dt, Nx):
        """(re)initialise the transport operator for a flow [mL/min]; keeps the profile if Nx is unchanged"""
        self.dt, self.Nx = float(dt), int(Nx)
        self.u = flow * 1000.0 / 60.0 / (math.pi * self.d ** 2 / 4.0 * self.eps)    # interstitial velocity [mm/s]
        self.D = self.u * self.L / (self.Bo if self.qref is None else self.Bo * self.qref / flow) + self.Di
        self.dx = self.L / (self.Nx - 1)
        if self.c is None or self.c.shape != (self.Nx, 2):
            self.c = np.zeros((self.Nx, 2)); self.qs = None
        if self.qs is None:
            self.qs = np.zeros((self.Nx, 2))                                      # q*(0) = 0
        dx, u, D = self.dx, self.u, self.D
        lo = np.empty((self.Nx, 2)); di = np.empty((self.Nx, 2)); up = np.empty((self.Nx, 2))
        lo[:] = D / dx ** 2 + u / (2 * dx)
        di[:] = -2 * D / dx ** 2
        up[:] = D / dx ** 2 - u / (2 * dx)
        di[0] = -2 * D / dx ** 2 - 2 * u / dx - u ** 2 / D                        # Danckwerts inlet (ghost node)
        up[0] = 2 * D / dx ** 2
        lo[0] = 0.0
        self.src0 = 2 * u / dx + u ** 2 / D
        lo[-1] = 2 * D / dx ** 2                                                  # dc/dx = 0 at the outlet
        di[-1] = -2 * D / dx ** 2
        up[-1] = 0.0
        self.A = (lo, di, up)

    def step(self, cin_new, cin_old):
        """one time step dt of this column alone; inlet at the new and the old time level; returns the outlet (2,)"""
        lo, di, up = self.A
        self.c, self.qs, _ = step_ldf(self.c, self.qs, np.asarray(cin_new, float), np.asarray(cin_old, float), lo, di, up,
                                      np.broadcast_to(np.asarray(self.src0, float), (2,)).copy(), self.eps, self.dt,
                                      np.broadcast_to(np.asarray(self.km, float), (2,)).copy(), self.H, self.b, self.lam,
                                      self.gc, self.mc, TOL, MAXIT, 0.5, THQ, False)
        return self.c[-1].copy()


def physical(d, base, real, Vs=None, eps=None):
    """parameter factors d (as estimated) -> physical parameters on top of the base model; Vs overrides the column volumes,
    eps the porosities of the columns (index i as e_i). Sets with e0..e3: same isotherm in all columns, porosity per column."""
    if "e0" in d:
        p = dict(base, Vs=[1.0] * 4 if Vs is None else list(Vs), L=L_COL)
        p["epsk"] = [float(x) for x in eps] if eps is not None else [EPS + d[f"e{i}"] for i in range(4)]
    else:
        p = dict(base, Vs=[v * d[f"c{i}"] for i, v in enumerate(real)] if Vs is None else list(Vs), L=L_COL_V1)
    p["V2"] *= d.get("fV2", 1.); p["V4"] *= d.get("fV4", 1.); p["BoG"] *= d["BoG"]; p["BoM"] *= d["BoM"]
    for k in ("aG", "aM", "sG", "sM", "qsat"): p[k] *= d.get(k, 1.)
    if d.get("Bo_qref") is not None: p["Bo_qref"] = float(d["Bo_qref"])      # variant: plate height proportional to the velocity
    return p


def columns(p):
    """the four columns (model index j) of a physical parameter set"""
    R = np.asarray(p["Vs"], float)[list(p["RPERM"])] * np.array([p["R1"], p["R2"], p["R3"], 1.0])
    r = p["sM"] / p["aM"]; rG = p["sG"] / (r * p["aG"])
    lamG, lamM = p["aG"] * R, p["aM"] * R
    HG = r * lamG; HG *= rG; HM = r * lamM
    bG, bM = HG / p["qsat"], HM / p["qsat"]
    cols = [Column(H=[HG[j], HM[j]], b=[bG[j], bM[j]], lam=[float(lamG[j]), float(lamM[j])], Bo=[p["BoG"], p["BoM"]],
                   km=[p["kmG"], p["kmM"]], gc=(p["dG"] * R[j], p["KG"], NHILL), mc=(p["dM"] * R[j], p["KM"], NHILL)) for j in range(4)]
    for j, c in enumerate(cols):
        c.qref = p.get("Bo_qref"); c.L = float(p.get("L", L_COL))
        if "epsk" in p: c.eps = float(p["epsk"][p["RPERM"][j]])
    return cols


# ------------------------------------------------------------------------------------------------------------- ring
class Ring:
    """state of the station: columns, pump lines, column fittings, zone lines; persists over the periods of one simulation"""
    def __init__(self, p, cF, nx=NX, bo_fac=None, ecv=None):
        self.cols = columns(p); self.nx = int(nx)
        if bo_fac is not None:                                                    # Bo x factor per model column (both sugars)
            for c, f in zip(self.cols, bo_fac): c.Bo = c.Bo * float(f)
        self.cF = np.asarray(cF, float); self.V2, self.V4 = float(p["V2"]), float(p["V4"])
        self.order = list(POS0); self.cin_prev = [np.zeros(2) for _ in range(4)]
        self.f2 = np.zeros((NT, 2)); self.f4 = np.zeros((NT, 2)); self.cl2 = self.cl4 = None
        self.t = 0.0; self.tstar = None; self.countdown = 0.0; self.dt = 1.0; self.loop = "closed"; self.copen = -1.0
        self.reset_ecv(**(ecv or {}))

    def reset_ecv(self, VDO=0.0, VDN=0.0, VE=0.0, V23=0.0, VR=0.0, V1=0.0, V0=0.0, nd=3, nz=5, n0=2):
        z = np.zeros
        self.E = dict(V1=0.0, V0=float(V0), F1=z((2, 2)), F0=z((int(n0), 2)), CL1=z(2), H1=np.array([False]), CL0=z(2), H0=np.array([False]),
                      VDO=float(VDO), VDN=float(VDN), DO=z((4, nd, 2)), CLO=z((4, 2)), HO=z((4, 1), bool), DN=z((4, nd, 2)), CLN=z((4, 2)),
                      HN=z((4, 1), bool), VZ=np.array([VE, V23, VR, V1], float), ZF=z((4, nz, 2)), CLZ=z((4, 2)), HZ=z((4, 1), bool), RC=z(2))

    def get_state(self):
        return dict(c=[c.c.copy() for c in self.cols], qs=[c.qs.copy() for c in self.cols], order=list(self.order),
                    countdown=float(self.countdown), cin_prev=[x.copy() for x in self.cin_prev], f2=self.f2.copy(), f4=self.f4.copy(),
                    cl2=None if self.cl2 is None else self.cl2.copy(), cl4=None if self.cl4 is None else self.cl4.copy(), t=float(self.t))

    def set_state(self, st):
        for j, col in enumerate(self.cols):
            col.c = st["c"][j].copy(); col.qs = st["qs"][j].copy()
        self.order = list(st["order"]); self.countdown = st["countdown"]; self.cin_prev = [x.copy() for x in st["cin_prev"]]
        self.f2[:] = st["f2"]; self.f4[:] = st["f4"]; self.t = st["t"]
        self.cl2 = None if st["cl2"] is None else st["cl2"].copy(); self.cl4 = None if st["cl4"] is None else st["cl4"].copy()

    def set_flows(self, QI, QII, QIV, QF):
        self.Q = dict(QI=QI, QII=QII, QIV=QIV, QF=QF); self.Q["QIII"] = QII + QF
        self._init_flows()

    def _init_flows(self):
        Q = self.Q; zq = [Q["QI"], Q["QII"], Q["QIII"], Q["QIV"]]
        for z, j in enumerate(self.order): self.cols[j].init(zq[z], self.dt, self.nx)

    def run(self, dts):
        """advance over the time steps dts [s] (rotating the ring at the switch); returns the outlets per step (n, 6):
        extract Gal/Man, raffinate Gal/Man, zone IV outlet Gal/Man"""
        dts = np.ascontiguousarray(dts, float); out = np.empty((len(dts), 6)); nit = np.zeros(2, np.int64); E = self.E; k = 0
        while k < len(dts):
            cols = self.cols
            C = np.stack([c.c for c in cols]); QS = np.stack([c.qs for c in cols])
            LO = np.stack([c.A[0] for c in cols]); DI_ = np.stack([c.A[1] for c in cols]); UP = np.stack([c.A[2] for c in cols])
            v2 = lambda v: np.ascontiguousarray(np.broadcast_to(np.asarray(v, float), (2,)))
            SRC0 = np.stack([v2(c.src0) for c in cols]); EP = np.array([c.eps for c in cols])
            KM = np.stack([v2(c.km) for c in cols]); H = np.stack([v2(c.H) for c in cols]); B = np.stack([v2(c.b) for c in cols])
            LAM = np.stack([v2(c.lam) for c in cols]); GC = np.stack([c.gc for c in cols]); MC = np.stack([c.mc for c in cols])
            Q = self.Q; Qz = np.array([Q["QI"], Q["QII"], Q["QIII"], Q["QIV"]], float)
            CL2 = np.zeros(2) if self.cl2 is None else np.array(self.cl2, float); H2 = np.array([self.cl2 is not None])
            CL4 = np.zeros(2) if self.cl4 is None else np.array(self.cl4, float); H4 = np.array([self.cl4 is not None])
            CINP = np.stack([np.asarray(x, float) for x in self.cin_prev])
            done, cd, switched = _run(C, QS, LO, DI_, UP, SRC0, EP, KM, H, B, LAM, GC, MC, np.array(self.order, np.int64), Qz, float(Q["QF"]),
                                      self.cF, self.loop == "closed", self.V2, self.V4, self.f2, self.f4, CL2, H2, CL4, H4, CINP,
                                      dts[k:], float(self.countdown), TOL, MAXIT, THQ, False, out[k:], nit, E["V1"], E["V0"], E["F1"], E["F0"],
                                      E["CL1"], E["H1"], E["CL0"], E["H0"], float(self.copen),
                                      *[E[n] for n in ("VDO", "VDN", "DO", "CLO", "HO", "DN", "CLN", "HN", "VZ", "ZF", "CLZ", "HZ", "RC")])
            for j, c in enumerate(cols): c.c = C[j].copy(); c.qs = QS[j].copy()
            if H2[0]: self.cl2 = CL2.copy()
            if H4[0]: self.cl4 = CL4.copy()
            self.cin_prev = [CINP[z].copy() for z in range(4)]
            self.t += float(dts[k:k + done].sum()); self.countdown = cd; self.dt = float(dts[k + done - 1])
            for c in cols: c.dt = self.dt
            if switched:                                                          # each column moves one zone back
                self.countdown += self.tstar * 60.0
                self.order = self.order[1:] + self.order[:1]
                self._init_flows()
            k += done
        return out


# ------------------------------------------------------------------------------------------------------------- one period
def schedule(T, dt0, dtmax, r):
    """time steps [s] of one period of T [s]: dt0, dt0 r, ... up to dtmax, scaled to sum exactly to T"""
    steps, t, dt = [], 0.0, float(dt0)
    while t + dt < T:
        steps.append(dt); t += dt; dt = min(dt * r, dtmax)
    rest = T - t
    if steps and rest < 0.5 * steps[-1]:
        steps[-1] += rest
    else:
        steps.append(rest)
    s = np.array(steps)
    return s * (T / s.sum())


def _edges(prof):
    return np.asarray(prof["edges"], float) if prof.get("edges") is not None else np.linspace(0.0, 1.0, len(prof["m"]) + 1)


def step_mult(prof, sched):
    """time mean of the piecewise-constant profile multiplier over each step"""
    m = np.asarray(prof["m"], float); T = float(np.sum(sched)); tE = np.cumsum(sched); tB = tE - sched
    e = _edges(prof) * T; out = np.zeros(len(sched))
    for j in range(len(m)):
        out += m[j] * np.clip(np.minimum(tE, e[j + 1]) - np.maximum(tB, e[j]), 0.0, None)
    return out / sched


def run_period(ring, Q, tstar, prof=None, vardt=VARDT, cut_s=(), on_chunk=None):
    """one switching period. Q = dict(QI, QII, QIV, QF[, parts]); with prof = PF the flows of each quarter come from Q["parts"]
    (4 values per flow; the profile multiplier 1..4 picks the quarter). cut_s: extra chunk boundaries [s] (profile snapshots);
    on_chunk(ring, t_end [s]) is called after each chunk. Returns the time steps [s] and the outlets per step (n, 6)."""
    ring.tstar = float(tstar); ring.countdown = float(tstar) * 60.0; T = float(tstar) * 60.0
    sched = schedule(T, *vardt); n = len(sched)
    mult = step_mult(prof, sched) if prof else np.ones(n)
    part = prof is not None and prof.get("t") == "QE" and "parts" in Q
    tb = np.cumsum(sched) - sched
    cuts = {0, n} | {int(i) for i in np.flatnonzero(np.abs(np.diff(mult)) > 1e-12) + 1} | {int(np.searchsorted(tb, s - 1e-9)) for s in cut_s}
    cuts = sorted(c for c in cuts if c <= n); outs = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if part:
            s = float(np.clip(mult[a], 1, 4)); f = {k: float(np.interp(s, [1, 2, 3, 4], v)) for k, v in Q["parts"].items()}
            ring.set_flows(f["QI"], f["QII"], f["QIV"], f["QF"] * 1.0)
        else:
            ring.set_flows(Q["QI"], Q["QII"], Q["QIV"], Q["QF"] * 1.0)
        outs.append(ring.run(sched[a:b]))
        if on_chunk is not None: on_chunk(ring, float(np.sum(sched[:b])))
    return sched, np.concatenate(outs)


# ------------------------------------------------------------------------------------------------------------- simulation
def simulate(p, hist, cF, ecv, st0=None, vardt=VARDT, to=.9, nx=NX, bo_fac=None):
    """run the periods hist = [(loop, QII, QIV, QE, QF[4 quarters], t*), ...] from the state st0 (None = clean columns).
    loop: closed | open | part (closed for the first `to` min, then open). Returns [(t*, t [min] of each step, outlets (n, 6))]."""
    ring = Ring(p, cF, nx, bo_fac, ecv)
    if st0 is not None: ring.set_state(st0)
    out = []
    for lo, q2, q4, qe, qf, T in hist:
        ring.copen = (T - to) * 60 if lo == "part" else -1.; ring.loop = "open" if lo == "open" else "closed"
        qf = np.asarray(qf, float); Q = dict(QI=q2 + qe, QII=q2, QIV=q4, QF=float(qf.mean())); prof = None
        if np.ptp(qf) > 0: Q["parts"] = {k: np.ones(4) * Q[k] for k in ("QI", "QII", "QIV")} | {"QF": qf}; prof = PF
        dts, o = run_period(ring, Q, T, prof, vardt)
        out.append((T, np.cumsum(dts) / 60, o))
    return out, ring


def warm_state(base, real, cF=(5.98, 8.80), n=48):
    """state after 48 periods of the base model (clean columns, no extra-column volumes besides the pump lines) at the set values of
    15 Dec 2026 (Q_I 2.277, Q_II 1.933, Q_IV 1.29, Q_F 0.361 mL/min, t* 661 s): the start of the plant history"""
    ring = Ring(dict(base, Vs=list(real)), list(cF))
    for _ in range(n): run_period(ring, dict(QI=2.277, QII=1.933, QIV=1.29, QF=.361), 661 / 60, None, VARDT_WARM)
    return ring.get_state()


def avg(out, i, a, b):
    """time mean of the 6 outlets from minute a of period i, lasting b min"""
    T0 = np.cumsum([0] + [o[0] for o in out]); t = np.concatenate([o[1] + T0[k] for k, o in enumerate(out[i:i + 7], i)])
    y = np.concatenate([o[2] for o in out[i:i + 7]]); w = np.diff(t, prepend=T0[i]); m = (t > T0[i] + a) & (t <= T0[i] + a + b)
    return (y[m] * w[m, None]).sum(0) / w[m].sum()
