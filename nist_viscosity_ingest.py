import os
"""Ingest NIST SRD 27 viscosity CSV into measured records on the 23-salt library.

Keeps rows whose every component is in the library, parses the composition split,
evaluates the stated viscosity law (Arrhenius +E / two-term E1 / VFT E2 / single
point DP / polynomial P2,P3) over its validity range, and emits (x, T, mu)
records with source='measured', w=1.0. Units are mN·s·m^-2 = mPa·s (file header),
i.e. already the model's unit. Composition-parametrised I1-I4 rows are skipped.
"""
import sys, csv, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from intellisalt import chem as C

R = 8.31441
IDX = {n: i for i, n in enumerate(C.NAMES)}


def _nums(s):
    out = []
    for tok in str(s).replace(" ", "").split("-"):
        tok = tok.strip()
        if tok == "":
            continue
        m = re.match(r"^[0-9]*\.?[0-9]+", tok)
        out.append(float(m.group()) if m else None)
    return out


def _mu(dtype, d, T):
    d = [None if x in ("", None) else float(x) for x in d]
    if dtype == "+E":
        return d[0] * np.exp(d[1] / (R * T))
    if dtype == "E1":
        return d[0] * np.exp(d[1] / (R * T) + d[2] / T ** 2)
    if dtype == "E2":
        return d[0] * np.exp(d[1] / (R * (T - d[2])))
    if dtype == "P2":
        return d[0] + d[1] * T + d[2] * T ** 2
    if dtype == "P3":
        return d[0] + d[1] * T + d[2] * T ** 2 + d[3] * T ** 3
    return None


def ingest(path, n_T=4):
    rows = list(csv.reader(open(path)))
    recs = []
    start = next(i for i, r in enumerate(rows) if r and r[0] == "Salt") + 1
    for r in rows[start:]:
        if len(r) < 9 or not r[0] or r[0].startswith('"'):
            continue
        salt, comp, dtype = r[0], r[1], r[2]
        comps = salt.split("-")
        if not all(c in IDX for c in comps):          # every component must be in the library
            continue
        if dtype in ("I1", "I2", "I3", "I4"):          # composition-parametrised: skip for now
            continue
        fr = _nums(comp)
        if len(fr) != len(comps) or any(f is None for f in fr):
            continue
        fr = np.array(fr, float)
        if fr.sum() <= 0:
            continue
        x = np.zeros(C.K);
        for c, f in zip(comps, fr):
            x[IDX[c]] += f
        x = x / x.sum()
        d = r[6:11]
        try:
            if dtype == "DP":
                Tm = re.match(r"^[0-9.]+", str(r[7]).strip())
                if not Tm:
                    continue
                T = float(Tm.group()); mu = float(r[6])
                Ts, mus = [T], [mu]
            else:
                tmin, tmax = float(r[3]), float(r[4])
                Ts = np.linspace(tmin, tmax, n_T)
                mus = _mu(dtype, d, Ts)
                if mus is None:
                    continue
        except (ValueError, TypeError, IndexError):
            continue
        fam = C.FAMILIES[C.FAM_ID[int(np.argmax(x))]]
        key = f"{salt}|{comp}"
        for T, mu in zip(np.atleast_1d(Ts), np.atleast_1d(mus)):
            if np.isfinite(mu) and 0 < mu < 1e4 and 250 < T < 2200:
                recs.append((key, fam, float(T), float(mu), x.copy()))
    return recs


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/nist_srd27_viscosity.csv"
    recs = ingest(path)
    import collections
    bysys = collections.defaultdict(list)
    for k, fam, T, mu, x in recs:
        bysys[k].append(fam)
    famc = collections.Counter(fam for _, fam, _, _, _ in recs)
    print(f"usable measured viscosity records: {len(recs)} across {len(bysys)} systems")
    print("by family (records):", dict(famc))
    sysfam = collections.Counter(v[0] for v in bysys.values())
    print("by family (systems): ", dict(sysfam))
    mus = np.array([mu for _, _, _, mu, _ in recs])
    print("mu range: %.3g - %.3g mPa*s  median %.2f" % (mus.min(), mus.max(), np.median(mus)))
    # save
    import pickle
    pickle.dump(recs, open("results_be/nist_visc_records.pkl", "wb"))
    print("saved -> results_be/nist_visc_records.pkl")
