import os
"""Ingest NIST SRD 27 density CSV into measured records on the 23-salt library.

Units g/cm^3 (header) -> kg/m^3 (x1000). Dominant type P1 is linear d = A + B*T;
DP is a single point. Composition-parametrised I1-I4 are skipped. Mirrors
nist_viscosity_ingest.
"""
import sys, csv, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from intellisalt import chem as C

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


def _rho(dtype, d, T):  # returns g/cm^3
    d = [None if x in ("", None) else float(x) for x in d]
    if dtype == "P1":
        return d[0] + d[1] * T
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
        if not all(c in IDX for c in comps):
            continue
        if dtype in ("I1", "I2", "I3", "I4"):
            continue
        fr = _nums(comp)
        if len(fr) != len(comps) or any(f is None for f in fr):
            continue
        fr = np.array(fr, float)
        if fr.sum() <= 0:
            continue
        x = np.zeros(C.K)
        for c, f in zip(comps, fr):
            x[IDX[c]] += f
        x = x / x.sum()
        d = r[6:11]
        try:
            if dtype == "DP":
                Tm = re.match(r"^[0-9.]+", str(r[7]).strip())
                if not Tm:
                    continue
                Ts, rhos = [float(Tm.group())], [float(r[6])]
            else:
                tmin, tmax = float(r[3]), float(r[4])
                Ts = np.linspace(tmin, tmax, n_T)
                rhos = _rho(dtype, d, Ts)
                if rhos is None:
                    continue
        except (ValueError, TypeError, IndexError):
            continue
        fam = C.FAMILIES[C.FAM_ID[int(np.argmax(x))]]
        key = f"{salt}|{comp}"
        for T, rho in zip(np.atleast_1d(Ts), np.atleast_1d(rhos)):
            rho_si = rho * 1000.0
            if np.isfinite(rho_si) and 500 < rho_si < 12000 and 250 < T < 2600:
                recs.append((key, fam, float(T), float(rho_si), x.copy()))
    return recs


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/nist_srd27_density.csv"
    recs = ingest(path)
    import collections, pickle
    famc = collections.Counter(fam for _, fam, _, _, _ in recs)
    sysc = collections.Counter(v for v in {k: f for k, f, _, _, _ in recs}.values())
    print(f"usable measured density records: {len(recs)} across {len({r[0] for r in recs})} systems")
    print("by family (records):", dict(famc))
    rho = np.array([r[3] for r in recs])
    print("rho range: %.0f - %.0f kg/m^3  median %.0f" % (rho.min(), rho.max(), np.median(rho)))
    pickle.dump(recs, open("results_be/nist_dens_records.pkl", "wb"))
    print("saved -> results_be/nist_dens_records.pkl")
