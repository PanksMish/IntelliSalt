"""Chemistry tables: elements, constituent salts, molecular graphs, descriptors.

Pure-salt values are rounded handbook-style figures used to parameterise the
synthetic benchmark (see oracle.py). They are NOT a curated experimental
database; replace this table with audited values when real data are used.
"""
from dataclasses import dataclass
import numpy as np

# element: (atomic number, group, period, Pauling EN, ionic radius [A],
#           valence state, 1st ionisation energy [eV], atomic mass)
ELEMENTS = {
    "Li": (3, 1, 2, 0.98, 0.76, 1, 5.39, 6.94),
    "Na": (11, 1, 3, 0.93, 1.02, 1, 5.14, 22.99),
    "K": (19, 1, 4, 0.82, 1.38, 1, 4.34, 39.10),
    "Cs": (55, 1, 6, 0.79, 1.67, 1, 3.89, 132.905),
    "Be": (4, 2, 2, 1.57, 0.45, 2, 9.32, 9.012),
    "Mg": (12, 2, 3, 1.31, 0.72, 2, 7.65, 24.305),
    "Ca": (20, 2, 4, 1.00, 1.00, 2, 6.11, 40.078),
    "Zn": (30, 12, 4, 1.65, 0.74, 2, 9.39, 65.38),
    "Zr": (40, 4, 5, 1.33, 0.72, 4, 6.63, 91.224),
    "F": (9, 17, 2, 3.98, 1.33, -1, 17.42, 18.998),
    "Cl": (17, 17, 3, 3.16, 1.81, -1, 12.97, 35.45),
    "N": (7, 15, 2, 3.04, 0.13, 5, 14.53, 14.007),
    "O": (8, 16, 2, 3.44, 1.40, -2, 13.62, 15.999),
    "C": (6, 14, 2, 2.55, 0.16, 4, 11.26, 12.011),
}
# anion: (central atom or None, n oxygen, charge, thermochemical radius [A])
ANIONS = {
    "F": (None, 0, 1, 1.33), "Cl": (None, 0, 1, 1.81),
    "NO3": ("N", 3, 1, 1.79), "NO2": ("N", 2, 1, 1.55), "CO3": ("C", 3, 2, 1.78),
}
FAMILIES = ["nitrate", "chloride", "fluoride", "carbonate"]


@dataclass(frozen=True)
class Salt:
    name: str
    family: str
    cation: str
    n_cat: int
    anion: str
    n_an: int
    Tm: float      # melting point [K]
    Td: float      # stability limit (decomposition / vapour-limited) [K]
    cp: float      # liquid heat capacity [J/g/K]
    k: float       # liquid thermal conductivity [W/m/K]
    rho0: float    # liquid density at Tm [kg/m3]
    drho: float    # -d(rho)/dT [kg/m3/K]
    mu0: float     # viscosity at Tm [mPa s]
    Ea: float      # viscous activation energy [J/mol]
    lam: float     # optical-basicity contribution
    cost: float    # indicative raw-material cost index [USD/kg]
    hygro: float   # 0..1 handling / hygroscopicity difficulty
    tox: float     # 0..1 toxicity / regulatory difficulty

    @property
    def n_eq(self):  # anion equivalents per formula unit
        return self.n_an * ANIONS[self.anion][2]

    @property
    def M(self):
        cen, n_o, _, _ = ANIONS[self.anion]
        m_an = ELEMENTS[self.anion][7] if cen is None else ELEMENTS[cen][7] + n_o * ELEMENTS["O"][7]
        return self.n_cat * ELEMENTS[self.cation][7] + self.n_an * m_an


S = Salt
SALTS = [
    # ---- nitrates / nitrites
    S("NaNO3", "nitrate", "Na", 1, "NO3", 1, 580, 850, 1.65, 0.51, 1900, 0.72, 2.9, 16000, 0.92, 0.5, 0.2, 0.1),
    S("KNO3", "nitrate", "K", 1, "NO3", 1, 607, 870, 1.39, 0.42, 1870, 0.73, 2.7, 17000, 1.00, 1.0, 0.1, 0.1),
    S("LiNO3", "nitrate", "Li", 1, "NO3", 1, 528, 840, 2.00, 0.58, 1780, 0.55, 5.5, 19000, 0.82, 5.0, 0.6, 0.1),
    S("Ca(NO3)2", "nitrate", "Ca", 1, "NO3", 2, 834, 800, 1.50, 0.50, 2100, 0.70, 9.0, 26000, 0.85, 0.3, 0.5, 0.1),
    S("Mg(NO3)2", "nitrate", "Mg", 1, "NO3", 2, 603, 700, 1.45, 0.48, 2000, 0.70, 11.0, 27000, 0.75, 0.6, 0.7, 0.1),
    S("NaNO2", "nitrate", "Na", 1, "NO2", 1, 544, 780, 1.70, 0.55, 1810, 0.70, 3.0, 15000, 0.95, 0.7, 0.3, 0.5),
    S("KNO2", "nitrate", "K", 1, "NO2", 1, 711, 800, 1.30, 0.45, 1790, 0.70, 2.4, 15000, 1.03, 1.2, 0.3, 0.5),
    S("CsNO3", "nitrate", "Cs", 1, "NO3", 1, 687, 830, 0.77, 0.40, 2820, 0.95, 2.2, 16000, 1.08, 45.0, 0.2, 0.1),
    # ---- chlorides
    S("NaCl", "chloride", "Na", 1, "Cl", 1, 1074, 1250, 1.14, 0.50, 1556, 0.54, 1.0, 22000, 1.00, 0.1, 0.1, 0.0),
    S("KCl", "chloride", "K", 1, "Cl", 1, 1043, 1230, 0.99, 0.39, 1527, 0.58, 1.1, 24000, 1.05, 0.3, 0.1, 0.0),
    S("MgCl2", "chloride", "Mg", 1, "Cl", 2, 987, 1050, 0.97, 0.40, 1680, 0.30, 2.2, 25000, 0.70, 0.4, 0.8, 0.1),
    S("CaCl2", "chloride", "Ca", 1, "Cl", 2, 1045, 1300, 0.89, 0.45, 2085, 0.42, 3.3, 27000, 0.80, 0.3, 0.6, 0.0),
    S("LiCl", "chloride", "Li", 1, "Cl", 1, 883, 1200, 1.48, 0.63, 1502, 0.43, 1.6, 19000, 0.92, 6.0, 0.7, 0.1),
    S("ZnCl2", "chloride", "Zn", 1, "Cl", 2, 563, 1005, 0.74, 0.30, 2514, 0.50, 8.0, 30000, 0.72, 1.5, 0.8, 0.5),
    # ---- fluorides
    S("LiF", "fluoride", "Li", 1, "F", 1, 1121, 1250, 2.47, 1.50, 1810, 0.49, 1.9, 24000, 0.80, 15.0, 0.1, 0.4),
    S("NaF", "fluoride", "Na", 1, "F", 1, 1269, 1300, 1.67, 1.00, 1950, 0.64, 1.5, 26000, 0.90, 1.5, 0.1, 0.5),
    S("KF", "fluoride", "K", 1, "F", 1, 1131, 1150, 1.15, 0.55, 1910, 0.65, 1.3, 23000, 0.97, 2.0, 0.6, 0.5),
    S("BeF2", "fluoride", "Be", 1, "F", 2, 827, 1150, 1.80, 0.80, 1950, 0.20, 15.0, 40000, 0.55, 80.0, 0.6, 1.0),
    S("ZrF4", "fluoride", "Zr", 1, "F", 4, 1183, 1050, 0.75, 0.30, 3600, 0.90, 3.0, 28000, 0.60, 30.0, 0.4, 0.5),
    S("MgF2", "fluoride", "Mg", 1, "F", 2, 1536, 1400, 1.50, 0.90, 2430, 0.50, 2.5, 30000, 0.65, 2.0, 0.1, 0.3),
    S("CaF2", "fluoride", "Ca", 1, "F", 2, 1691, 1450, 1.28, 0.80, 2520, 0.40, 2.5, 30000, 0.75, 0.5, 0.1, 0.2),
    # ---- carbonates
    S("Li2CO3", "carbonate", "Li", 2, "CO3", 1, 996, 1080, 2.50, 0.65, 1830, 0.37, 6.0, 33000, 0.90, 12.0, 0.2, 0.2),
    S("Na2CO3", "carbonate", "Na", 2, "CO3", 1, 1131, 1250, 1.79, 0.50, 1970, 0.45, 3.4, 30000, 1.05, 0.3, 0.2, 0.0),
    S("K2CO3", "carbonate", "K", 2, "CO3", 1, 1164, 1270, 1.51, 0.45, 1900, 0.44, 2.7, 29000, 1.15, 1.0, 0.3, 0.0),
]
K = len(SALTS)
NAMES = [s.name for s in SALTS]
IDX = {s.name: i for i, s in enumerate(SALTS)}
FAM_ID = np.array([FAMILIES.index(s.family) for s in SALTS])
FAM_MEMBERS = [np.where(FAM_ID == f)[0] for f in range(len(FAMILIES))]
NMAX = max(len(m) for m in FAM_MEMBERS)


def arr(attr):
    return np.array([getattr(s, attr) for s in SALTS], dtype=float)


MOLAR_MASS = arr("M")
N_EQ = arr("n_eq")
LAM = arr("lam")
R_CAT = np.array([ELEMENTS[s.cation][4] for s in SALTS])
Z_CAT = np.array([ELEMENTS[s.cation][5] for s in SALTS], dtype=float)
EN_CAT = np.array([ELEMENTS[s.cation][3] for s in SALTS])
IE_CAT = np.array([ELEMENTS[s.cation][6] for s in SALTS])
R_AN = np.array([ANIONS[s.anion][3] for s in SALTS])
Z_AN = np.array([ANIONS[s.anion][2] for s in SALTS], dtype=float)
N_CAT = arr("n_cat")
N_AN = arr("n_an")


def comp_vector(d):
    """{'NaCl': 0.3, ...} -> normalised K-vector of mole fractions."""
    x = np.zeros(K)
    for name, v in d.items():
        x[IDX[name]] = v
    return x / x.sum()


def wt_to_mol(d):
    x = np.zeros(K)
    for name, v in d.items():
        x[IDX[name]] = v / SALTS[IDX[name]].M
    return x / x.sum()


def mass_fractions(X):
    W = X * MOLAR_MASS
    return W / W.sum(-1, keepdims=True)


def optical_basicity(X):
    """Eq. (optical_basicity): equivalent-weighted mean of component basicities."""
    X = np.atleast_2d(X)
    return (X * N_EQ * LAM).sum(-1) / (X * N_EQ).sum(-1)


def descriptors(X):
    """phi = [M, r, chi, z, I, Lambda] (Eq. descriptor_vector), mixture level."""
    X = np.atleast_2d(X)
    return np.stack([X @ MOLAR_MASS, X @ R_CAT, X @ EN_CAT, X @ Z_CAT, X @ IE_CAT,
                     optical_basicity(X)], axis=1)


def mlip_surrogate_descriptors(X, T):
    """Stand-in for MLIP-derived atomistic descriptors (z_MLIP).

    No interatomic-potential simulations are run here. These are cheap analytic
    ion-interaction proxies with the same role in the pipeline (an extra
    descriptor block and the input of the f_MLIP branch). Swap this function
    for real MLIP/MD descriptors (e.g. RDF peaks, coordination numbers,
    cohesive energies) when they are available.
    """
    X = np.atleast_2d(X)
    T = np.broadcast_to(np.asarray(T, float), (X.shape[0],))
    d0 = R_CAT + R_AN
    coul = Z_CAT * Z_AN / d0                      # Coulomb contact energy proxy
    ion_pot = Z_CAT / R_CAT                       # cation field strength
    vol = N_CAT * R_CAT ** 3 + N_AN * R_AN ** 3   # ionic volume proxy

    def mean_var(p):
        m = X @ p
        return m, X @ (p ** 2) - m ** 2

    m_c, v_c = mean_var(coul)
    m_p, v_p = mean_var(ion_pot)
    m_r, v_r = mean_var(R_CAT)
    m_z, v_z = mean_var(Z_CAT)
    m_v, _ = mean_var(vol)
    m_m, v_m = mean_var(MOLAR_MASS)
    gamma = m_c / (T / 1000.0)                    # coupling-strength analogue
    return np.stack([m_c, v_c, m_p, v_p, v_r, v_z, m_v, v_m / m_m ** 2, gamma], axis=1)


def build_graphs():
    """Molecular graph G=(V,E) for each constituent salt (Eq. molecular_graph).

    Nodes: atoms of one formula unit, features [AN, GR, PR, chi, r, Z]
    (Eq. node_features). Edges: covalent centre-O bonds inside polyatomic
    anions and ionic cation-anion contacts.
    Returns node features (n,6), dense adjacency (n,n), pooling matrix (K,n).
    """
    feats, edges, owner = [], [], []
    for si, s in enumerate(SALTS):
        base = len(feats)
        cat_ids, contact_ids = [], []
        for _ in range(s.n_cat):
            cat_ids.append(len(feats)); feats.append(ELEMENTS[s.cation][:6]); owner.append(si)
        cen, n_o, _, _ = ANIONS[s.anion]
        for _ in range(s.n_an):
            if cen is None:
                contact_ids.append(len(feats)); feats.append(ELEMENTS[s.anion][:6]); owner.append(si)
            else:
                c = len(feats); feats.append(ELEMENTS[cen][:6]); owner.append(si)
                for _ in range(n_o):
                    o = len(feats); feats.append(ELEMENTS["O"][:6]); owner.append(si)
                    edges.append((c, o)); contact_ids.append(o)
        for c in cat_ids:
            for a in contact_ids:
                edges.append((c, a))
        assert len(feats) > base
    n = len(feats)
    H = np.array(feats, dtype=float)
    H = (H - H.mean(0)) / (H.std(0) + 1e-9)
    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    A = A / np.maximum(A.sum(1, keepdims=True), 1.0)   # mean aggregation
    P = np.zeros((K, n))
    for node, si in enumerate(owner):
        P[si, node] = 1.0
    P = P / P.sum(1, keepdims=True)
    return H, A, P


def formula(x, tol=1e-3, basis="mol"):
    idx = [i for i in np.argsort(-x) if x[i] > tol]
    v = x if basis == "mol" else mass_fractions(x[None])[0]
    return "-".join(NAMES[i] for i in idx) + " (" + "-".join(f"{100 * v[i]:.1f}" for i in idx) + f" {basis}%)"
