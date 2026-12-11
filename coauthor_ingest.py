import os
"""Ingest the co-author's literature-extracted dataset (filled template xlsx).

Main sheet (dataset_template_PG): point values for Tm, Td, Cp, k (measured tier).
property_equations sheet: rho(T), mu(T), Cp(T) correlations -> evaluated over their
valid T range into (x, T, value) records. 29/32 systems map onto the 23-salt library;
3 CsNO3 systems are skipped. Viscosity coefficients are parsed from the equation
STRING (the p2 column stores Ea, not Ea/R); density/Cp/k use the clean p-columns.
Fidelity weight: 1.0 for fits with R2>=0.99, 0.7 for 0.9-0.99, 0.4 for weak/large-error.
"""
import sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from intellisalt import chem as C

LIB = set(C.NAMES)
IDX = {n: i for i, n in enumerate(C.NAMES)}
XF = "data/raw/coauthor_measured_nitrate_literature.xlsx"


def _num(s):
    s = str(s).replace("−", "-").replace("×10⁻", "e-").replace("×", "*")
    m = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", s)
    return [float(x) for x in m]


def _compvec(row):
    x = np.zeros(C.K)
    for i in (1, 2, 3, 4, 5):
        s, f = row.get(f"salt{i}"), row.get(f"frac{i}")
        if pd.notna(s) and pd.notna(f):
            if s not in LIB:
                return None
            x[IDX[s]] += float(f)
    if x.sum() <= 0:
        return None
    return x / x.sum()


def _qual_w(fit):
    fit = str(fit).lower()
    r2 = re.search(r"r2[^\d]*([01]\.\d+)", fit) or re.search(r"r2>([01]\.\d+)", fit)
    err = re.search(r"(\d+)\s*%", fit)
    if r2 and float(r2.group(1)) >= 0.99:
        w = 1.0
    elif r2 and float(r2.group(1)) >= 0.90:
        w = 0.7
    elif r2:
        w = 0.4
    else:
        w = 0.8
    if err and float(err.group(1)) > 30:
        w = min(w, 0.4)
    return w


def _eval_visc(eq, T):
    e = eq.replace("−", "-").replace(" ", "")
    m = re.search(r"log.*?=(-?[\d.]+)\+([\d.]+)/\(T-([\d.]+)\)", e)
    if m:
        a, b, c = map(float, m.groups()); return 10 ** (a + b / (T - c))
    m = re.search(r"([\d.]+)\*?exp\(([\d.]+)/T\)", e) or re.search(r"([\d.]+)×?exp\(([\d.]+)/T\)", e)
    if m:
        A, B = map(float, m.groups()); return A * np.exp(B / T)
    m = re.search(r"exp\((-?[\d.]+)\+([\d.]+)/T\)", e)
    if m:
        a, b = map(float, m.groups()); return np.exp(a + b / T)
    return None


def ingest():
    main = pd.read_excel(XF, sheet_name="dataset_template_PG")
    eqs = pd.read_excel(XF, sheet_name="property_equations")
    main = main[main.system_id.astype(str).str.startswith("S000")].copy()
    comp = {}
    for _, r in main.iterrows():
        x = _compvec(r)
        if x is not None:
            comp[r.system_id] = (x, r.family)
    recs = {p: [] for p in ["Tm", "Td", "Cp", "k", "rho", "mu"]}

    # point values from main sheet
    pmap = dict(Tm="Tm_K", Td="Td_K", Cp="Cp_J_gK", k="k_W_mK")
    for _, r in main.iterrows():
        if r.system_id not in comp:
            continue
        x, fam = comp[r.system_id]
        for p, col in pmap.items():
            if pd.notna(r[col]):
                T = r["T_K"] if pd.notna(r["T_K"]) else np.nan
                recs[p].append((r.system_id, fam, float(T) if not np.isnan(T) else None, float(r[col]), 1.0, x))

    # T-dependent equations
    for _, r in eqs.iterrows():
        sid = r["system_id"]
        if pd.isna(sid) or sid not in comp:
            continue
        x, fam = comp[sid]
        prop = str(r["property"]).strip().lower()
        tmin, tmax = r["Tmin_K"], r["Tmax_K"]
        w = _qual_w(r["fit quality"])
        if pd.isna(tmin) or pd.isna(tmax):
            Ts = [np.nanmean([r.get("Tmin_K", 700), r.get("Tmax_K", 700)])] if pd.notna(tmin) else [700.0]
        else:
            Ts = np.linspace(float(tmin), float(tmax), 4)
        for T in np.atleast_1d(Ts):
            if prop == "density":
                p1, p2 = r["p1"], r["p2"]; val = p1 + (p2 * T if pd.notna(p2) else 0); key = "rho"
            elif prop == "viscosity":
                val = _eval_visc(str(r["equation (T in K)"]), T); key = "mu"
            elif prop == "cp":
                p1, p2 = r["p1"], r["p2"]; val = p1 + (p2 * T if pd.notna(p2) else 0); key = "Cp"
            elif "conduct" in prop:
                p1, p2 = r["p1"], r["p2"]; val = p1 + (p2 * T if pd.notna(p2) else 0); key = "k"
            else:
                continue
            if val is None or not np.isfinite(val):
                continue
            # physical-range filters (drop fit extrapolation artifacts)
            if key == "k" and not (0.1 < val < 3.0):
                continue
            if key == "mu" and not (0.3 < val < 500.0):     # nitrate TES viscosities
                continue
            if key == "rho" and not (1000 < val < 3000):
                continue
            if key == "Cp" and not (0.5 < val < 3.0):
                continue
            recs[key].append((sid, fam, float(T), float(val), w, x))
    return recs, comp


if __name__ == "__main__":
    recs, comp = ingest()
    import pickle
    pickle.dump(recs, open("results_be/coauthor_records.pkl", "wb"))
    print("mapped systems:", len(comp))
    for p in ["Tm", "Td", "Cp", "k", "rho", "mu"]:
        rs = recs[p]
        nsys = len({r[0] for r in rs})
        vals = [r[3] for r in rs]
        if vals:
            print("  %-4s records=%3d systems=%2d  range %.3g..%.3g  mean_w=%.2f"
                  % (p, len(rs), nsys, min(vals), max(vals), np.mean([r[4] for r in rs])))
    print("saved -> results_be/coauthor_records.pkl")
