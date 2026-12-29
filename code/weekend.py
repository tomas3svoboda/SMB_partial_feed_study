"""HPLC of the samples of the last two phases, analysed after the campaign (data/hplc/weekend.csv, same evaluation as hplc.py):
feed dilutions, eluent blanks, repeats, the Ext 15 / Raf 11 mass balance, the 1-min extract vials F036-F055 and the raffinate vials
RF 001-025 against the paper model (results/fig_data.pkl) and, for the extract vials, against the extract RI of the same period
(leak-corrected response, ri_gain.py). None of these data is in the estimation: all are held out.
Transport RI cell -> vial: as estimated (plug V_t, then mixed V_m) and re-estimated on the vials (diagnostic).
Raffinate vials: model raffinate at the RI cell, flow-weighted, plug volume V_R from the RI cell to the vial fitted on the
vials (not known), raffinate flow Q_II + Q_F(t) - Q_IV of the simulated history.
Writes results/weekend.json and output/tables/tab_vials_ext.tex, tab_vials_raf.tex (SI section "Fractions within the switching period").   python weekend.py"""
import os, csv, json, pickle
import numpy as np
from common import DATA, RES as DD, TAB, ts as epoch

CF_TAB = (5.98, 9.03)                     # feed of the mass balances (SI "Mass balances of the sampled cycles")
M_RAF11 = 34.5                            # Raf 11 beaker: 67.1 g full - 32.6 g tare (lab notebook 18 Dec 16:45)
pu = lambda q: 100 * q[1] / (q[0] + q[1])


def _csv(*p):
    with open(os.path.join(DATA, *p), newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


BAL = {(r["balance"], r["t_requested"]): float(r["mass_g"]) for r in _csv("plant", "balances.csv")}
def mass_at(bal, t):
    """balance reading within 3 s of the plant time t (data/plant/balances.csv)"""
    return BAL[(bal, t)]


def mixed(u, c, tm):
    f = np.exp(-(u[1] - u[0]) / tm); z = c[0]; cm = np.empty_like(c)
    for n in range(len(u)): z = f * z + (1 - f) * c[n]; cm[n] = z
    return cm


def ext_vial(tt, c, a, b, Vt, Vm, Q):
    """vial content for the vial clock window [a, a+b] min (from the period start); signal c(tt) at the RI cell; constant flow Q"""
    dl, tm = Vt / Q, max(Vm / Q, 1e-3); u = np.arange(a - dl - 6 * tm - .5, a + b - dl, 1 / 120)
    cm = mixed(u, np.interp(u, tt, c), tm); return cm[u >= a - dl].mean()


def main():
    H = {r["sample"]: dict(gal=float(r["Gal"]), man=float(r["Man"]), sum=float(r["sum"]), bad=bool(int(r["bad"]))) for r in _csv("hplc", "weekend.csv")}
    F = pickle.load(open(os.path.join(DD, "fig_data.pkl"), "rb")); C = json.load(open(os.path.join(DD, "ri_gain.json")))
    L = np.load(os.path.join(DD, "longrun.npz")); d = F["d"]; M = F["M"]; P = F["periods"]
    h = lambda n: H[n]; q = lambda n: np.array([h(n)["gal"], h(n)["man"]])
    out = dict(note=__doc__.split("\n")[0], tag=F["tag"])
    # ---- feed, blanks, repeats, failed injections
    fd = np.array([q("Feed_1to1"), 5 * q("Feed_1to5"), 10 * q("Feed_1to10"), 10 * q("Feed_1to10_rep1")])
    out["feed"] = dict(gal=float(fd[:, 0].mean()), man=float(fd[:, 1].mean()), gal_sd=float(fd[:, 0].std(ddof=1)), man_sd=float(fd[:, 1].std(ddof=1)),
                       pur=float(pu(fd.sum(0))), sum_1to1=float(fd[0].sum()), sum_dil=float(fd[1:].sum(1).mean()))
    bl = [n for n in H if "Eluent" in n]; out["blank_max"] = float(max(abs(H[n]["sum"]) for n in bl)); out["n_blank"] = len(bl)
    out["rep"] = {n: float(100 * abs(h(n)["sum"] - h(n + "_rep1")["sum"]) / h(n)["sum"]) for n in ("Ext_15", "Raf_11")}
    out["bad"] = sorted(n for n in H if H[n]["bad"])
    # ---- Ext 15 / Raf 11 balance (cycle 16:03:34-16:43:38)
    a, b = "2026-12-18T16:03:31", "2026-12-18T16:43:35"
    mF = mass_at("feed", a) - mass_at("feed", b); mE = mass_at("extract", b) - mass_at("extract", a)
    e15 = (q("Ext_15") + q("Ext_15_rep1")) / 2; r11 = (q("Raf_11") + q("Raf_11_rep1")) / 2
    fed = mF * np.array(CF_TAB); ex = mE * e15; ra = M_RAF11 * r11; rec = 100 * (ex + ra) / fed
    out["bal15"] = dict(m_feed=mF, m_ext=mE, m_raf=M_RAF11, fed=fed.tolist(), ext=ex.tolist(), raf=ra.tolist(), rec_gal=float(rec[0]), rec_man=float(rec[1]),
                        rec_tot=float(100 * (ex + ra).sum() / fed.sum()), R_E=float(100 * ex[1] / fed[1]), Q_F=mF / 40.07)
    out["Raf_11"] = dict(meas=r11.tolist(), model=list(map(float, M["Raf_11"])), pur=float(pu(r11)), pur_mod=float(pu(M["Raf_11"])))
    out["Ext_15_rep"] = e15.tolist()
    # ---- extract vials: model as estimated (fig_data M), RI of the same period, re-estimated transport
    QE = F["QE7"]; t, ext, sw = L["t"], L["ext"], L["sw"][:, 0]; kB = lambda B: C["k0"] + C["k1"] * np.clip(B, C["Bmin"], C["Bmax"])
    V = {}
    for key, start, n0, per in (("partial", "2026-12-18T12:43:14", 36, 284), ("constant", "2026-12-18T15:43:32", 46, 302)):
        s0 = epoch(start); j = int(np.argmin(np.abs(sw - s0))); a0 = sw[j]
        cmin = [(P[i][3][:, 0] + P[i][3][:, 1]).min() for i in (per - 1, per)]
        tt, ck, cg = [], [], []
        for k, cm_ in zip((j - 1, j), cmin):                               # RI above the period minimum + model period minimum
            m = (t >= sw[k]) & (t < sw[k + 1]); e = ext[m]; B = np.nanmin(e[8:-8])
            tt.append((t[m] - a0) / 60); ck.append((e - B) / kB(B) + cm_); cg.append((e - B) / F["G"] + cm_)
        tt, ck, cg = map(np.concatenate, (tt, ck, cg))
        mt = np.concatenate([P[i][2] + P[i][0] - P[per][0] for i in (per - 1, per)]); mc = np.concatenate([P[i][3][:, :2] for i in (per - 1, per)])
        names = [f"F0{n0 + k}" for k in range(10)]; ok = [not h("Ext_" + n)["bad"] for n in names]
        hp = np.array([[h("Ext_" + n)["gal"], h("Ext_" + n)["man"]] for n in names])
        V[key] = dict(per=per, start=start, names=names, ok=ok, hp=hp, mod=np.array([M[n] for n in names]),
                      ri_k=np.array([ext_vial(tt, ck, k, 1., F["Vt"], F["Vm"], QE) for k in range(10)]),
                      ri_G=np.array([ext_vial(tt, cg, k, 1., F["Vt"], F["Vm"], QE) for k in range(10)]), tt=tt, ck=ck, mt=mt, mc=mc)
    grid = [(vt, vm) for vt in np.arange(0, 1.6001, .025) for vm in (.001, .025, .05, .075, .1, .15, .2, .25, .3, .362, .45)]
    def sse(sig):
        r = []
        for vt, vm in grid:
            s = 0.
            for key, v in V.items():
                o = np.array(v["ok"]); hs = v["hp"].sum(1)
                pred = np.array([sig(v, k, vt, vm) for k in range(10)])
                s += np.sum((hs[o] - pred[o]) ** 2)
            r.append((s, vt, vm))
        return min(r)
    sm = sse(lambda v, k, vt, vm: ext_vial(v["mt"], v["mc"].sum(1), k, 1., vt, vm, QE)); sr = sse(lambda v, k, vt, vm: ext_vial(v["tt"], v["ck"], k, 1., vt, vm, QE))
    out["transport"] = dict(est=(float(F["Vt"]), float(F["Vm"])), model=(float(sm[1]), float(sm[2])), ri=(float(sr[1]), float(sr[2])))
    ev = {}; rows = []
    for key, v in V.items():
        o = np.array(v["ok"]); hs = v["hp"].sum(1); ms = v["mod"].sum(1)
        m2 = np.array([[ext_vial(v["mt"], v["mc"][:, c], k, 1., sm[1], sm[2], QE) for c in (0, 1)] for k in range(10)])
        r2 = np.array([ext_vial(v["tt"], v["ck"], k, 1., sr[1], sr[2], QE) for k in range(10)])
        sw_ = lambda x: float(np.ptp(hs[o]) / np.ptp(x[o]))
        ev[key] = dict(names=v["names"], ok=v["ok"], hp=v["hp"].tolist(), mod=v["mod"].tolist(), mod2=m2.tolist(), ri_k=v["ri_k"].tolist(), ri_G=v["ri_G"].tolist(),
                       pur=[float(pu(x)) for x in v["hp"]], pur_mod=[float(pu(x)) for x in v["mod"]], pur_mod2=[float(pu(x)) for x in m2],
                       pur_lo=float(min(pu(x) for x, k in zip(v["hp"], o) if k)), pur_hi=float(max(pu(x) for x, k in zip(v["hp"], o) if k)),
                       dpur_max=float(max(abs(pu(x) - pu(y)) for x, y, k in zip(v["hp"], v["mod"], o) if k)),
                       dpur_max2=float(max(abs(pu(x) - pu(y)) for x, y, k in zip(v["hp"], m2, o) if k)),
                       mean_pur=float(pu(v["hp"][o].sum(0))), mean_pur_mod=float(pu(v["mod"][o].sum(0))),
                       ratio_mean_mod=float(hs[o].mean() / ms[o].mean()), ratio_mean_rik=float(hs[o].mean() / v["ri_k"][o].mean()), ratio_mean_riG=float(hs[o].mean() / v["ri_G"][o].mean()),
                       swing_meas=float(np.ptp(hs[o])), swing_mod=float(np.ptp(ms[o])), swing_ratio_mod=sw_(ms), swing_ratio_mod2=sw_(m2.sum(1)), swing_ratio_rik=sw_(v["ri_k"]), swing_ratio_ri2=sw_(r2),
                       rms_mod=float(np.sqrt(np.mean((hs[o] - ms[o]) ** 2))), rms_mod2=float(np.sqrt(np.mean((hs[o] - m2.sum(1)[o]) ** 2))),
                       rms_rik=float(np.sqrt(np.mean((hs[o] - v["ri_k"][o]) ** 2))), rms_ri2=float(np.sqrt(np.mean((hs[o] - r2[o]) ** 2))),
                       tot_ratio_lo=float(min(hs[o] / ms[o])), tot_ratio_hi=float(max(hs[o] / ms[o])))
        for k, n in enumerate(v["names"]):
            g_, m_ = v["hp"][k]
            meas = (r"\multicolumn{4}{c}{no sample injected (air)}" if not v["ok"][k] else f"{g_:.3f} & {m_:.3f} & {g_ + m_:.3f} & {pu((g_, m_)):.1f}")
            rows.append(f"{n} & {key} & {k}--{k + 1} & {meas} & {v['mod'][k].sum():.3f} & {pu(v['mod'][k]):.1f} & {m2[k].sum():.3f} & {pu(m2[k]):.1f} \\\\")
    out["ext_vials"] = ev
    with open(os.path.join(TAB, "tab_vials_ext.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("% generated by code/weekend.py -- do not edit\n" + "\n".join(rows) + "\n")
    # ---- raffinate vials: flow-weighted, plug volume V_R from the raffinate RI cell to the vial
    Q2r = {262: 1.945, 285: 1.970 * 1.868 / 1.85, 303: 1.970 * 1.868 / 1.85}; Q4 = 1.350 * d["fIV2"] / 1.048
    qF = lambda per, tt: (np.where(((tt % F["TP"]) / F["TP"]) < .5, 2 * .198, 0.) if per < 286 else np.full_like(tt, .202))
    RFS = dict(p193=(262, 1, 5, 2.), p197=(285, 6, 10, 1.), c197=(303, 16, 10, 1.))
    RG_ = {}
    for k, (per, n0, nn, w) in RFS.items():                       # model raffinate at the RI cell on a volume coordinate
        ks = [j for j in (per - 2, per - 1, per) if j in P]; t0 = P[per][0]
        tt = np.concatenate([P[j][2] + P[j][0] - t0 for j in ks]); cc = np.concatenate([P[j][3][:, 2:4] for j in ks])
        u = np.arange(tt[0], tt[-1], 1 / 240); Q = Q2r[per] * d["fII"] + qF(per, u - u[0] + (P[ks[0]][0] - t0)) - Q4   # [mL/min]
        Vc = np.concatenate([[0], np.cumsum(.5 * (Q[1:] + Q[:-1]) * np.diff(u))]); vg = np.arange(0, Vc[-1], .004)
        RG_[k] = (u, Vc, vg, np.c_[np.interp(np.interp(vg, Vc, u), tt, cc[:, 0]), np.interp(np.interp(vg, Vc, u), tt, cc[:, 1])], float((np.interp(nn * w, u, Vc) - np.interp(0, u, Vc)) / (nn * w)))
    def raf_vials(key, nn, w, VR, VmR):
        """vial = volume-weighted mean over its volume window, fluid from the RI cell through a plug VR and a mixed volume VmR"""
        u, Vc, vg, cv, Qm = RG_[key]; z = cv.copy()
        if VmR > 1e-6: z = np.c_[mixed(vg, cv[:, 0], VmR), mixed(vg, cv[:, 1], VmR)]
        res = []
        for j in range(nn):
            va, vb = np.interp([j * w, (j + 1) * w], u, Vc) - VR; m = (vg >= va) & (vg < vb); res.append(z[m].mean(0))
        return np.array(res), Qm
    hpR = {k: np.array([q(f"Raf_RF{n0 + j:03d}") for j in range(nn)]) for k, (per, n0, nn, w) in RFS.items()}
    scan = []
    for VR in np.arange(0, 3.001, .05):
        for VmR in (0., .05, .1, .2, .3, .4, .5, .6, .8, 1.0):
            s = sum(np.sum((hpR[k].sum(1) - raf_vials(k, nn, w, VR, VmR)[0].sum(1)) ** 2) for k, (per, n0, nn, w) in RFS.items()); scan.append((s, VR, VmR))
    VRb, VmRb = min(scan)[1:]; VRp = min(r for r in scan if r[2] == 0.)[1]; rv = {}; rows = []
    for k, (per, n0, nn, w) in RFS.items():
        mo, Qm = raf_vials(k, nn, w, VRb, VmRb); mo0, _ = raf_vials(k, nn, w, 0., 0.); mop, _ = raf_vials(k, nn, w, VRp, 0.); hs = hpR[k]
        rv[k] = dict(per=per, names=[f"RF{n0 + j:03d}" for j in range(nn)], hp=hs.tolist(), mod=mo.tolist(), mod0=mo0.tolist(), Qmean=Qm,
                     pur=[float(pu(x)) for x in hs], pur_mod=[float(pu(x)) for x in mo], pur_lo=float(min(pu(x) for x in hs)), pur_hi=float(max(pu(x) for x in hs)),
                     tot_lo=float(hs.sum(1).min()), tot_hi=float(hs.sum(1).max()), mean_pur=float(pu(hs.sum(0))), mean_pur_mod=float(pu(mo.sum(0))),
                     mean_tot=float(hs.sum(1).mean()), mean_tot_mod=float(mo.sum(1).mean()), rms=float(np.sqrt(np.mean((hs.sum(1) - mo.sum(1)) ** 2))),
                     rms0=float(np.sqrt(np.mean((hs.sum(1) - mo0.sum(1)) ** 2))), rmsp=float(np.sqrt(np.mean((hs.sum(1) - mop.sum(1)) ** 2))),
                     dpur_max=float(max(abs(pu(x) - pu(y)) for x, y in zip(hs, mo))))
        lab = {"p193": "partial, 1.930", "p197": "partial, 1.970", "c197": "constant, 1.970"}[k]
        for j in range(nn):
            g_, m_ = hs[j]; rows.append(f"RF~{n0 + j:03d} & {lab} & {j * w:.0f}--{(j + 1) * w:.0f} & {g_:.3f} & {m_:.3f} & {g_ + m_:.3f} & {pu((g_, m_)):.1f} & {mo[j].sum():.3f} & {pu(mo[j]):.1f} \\\\")
    out["raf_vials"] = rv; out["VR"] = float(VRb); out["VmR"] = float(VmRb); out["VR_plug"] = float(VRp); out["VR_scan"] = [tuple(map(float, r)) for r in scan]
    with open(os.path.join(TAB, "tab_vials_raf.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("% generated by code/weekend.py -- do not edit\n" + "\n".join(rows) + "\n")
    json.dump(out, open(os.path.join(DD, "weekend.json"), "w"), indent=1)
    fe = out["feed"]; b_ = out["bal15"]
    print(f"weekend: feed {fe['gal']:.3f} / {fe['man']:.3f} g/L ({fe['pur']:.1f} % Man); balance recovered {b_['rec_tot']:.0f} %; raffinate line V_R {VRb:.2f} + {VmRb:.2f} mL")


if __name__ == "__main__": main()
