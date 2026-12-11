# Data

| file | content | source |
|---|---|---|
| `data/raw/nist_srd27_density.csv`, `nist_srd27_viscosity.csv` | NIST SRD 27 exports: evaluated correlations sampled at four temperatures, not raw measurements | NIST Standard Reference Database 27 |
| `data/raw/coauthor_measured_nitrate_literature.xlsx` | literature extraction for nitrate mixtures, with source and fit-quality weight. Density/viscosity are evaluations of reported equations (several fitted to digitized figures); some k values are derived and some Cp values are averages | compiled by the authors; each row carries its reference |
| `data/nist_measured_*.csv`, `coauthor_measured_dataset.csv` | processed records (mole fractions, T in K) | output of the ingest scripts |
| `data/lit_cpk_nonnitrate.csv` | 21 Cp/k points: chloride eutectic, FLiNaK, Li-Na-K carbonate | papers cited in the manuscript |
| `data/IntelliSalt_real_eutectic_records.csv` | measured eutectic compositions and temperatures | Janz et al. 1978 and literature |
| `data/mstdb_public/mstdb_rk_density.csv`, `mstdb_rk_viscosity.csv` | Redlich-Kister excess parameters for chloride and fluoride pairs, transcribed from the public report ORNL/TM-2025/4159 (Tables 3-4), https://www.osti.gov/servlets/purl/3002157. Density in g/cm3 (A+BT); viscosity excess is in ln(viscosity), A+BT+CT^2. Not the full MSTDB-TP database | Chesser et al., ORNL, 2025 |

Check the redistribution terms of every raw source before publishing this repository.

Reference correlations used by `extra_checks.py literature` (typed into the script): Solar Salt density and viscosity
from D. A. Nissen, J. Chem. Eng. Data 27 (1982) 269 (Celsius form as in SAND2001-2100); Solar Salt Cp and k, and all
Hitec values, from the compilation of Serrano-Lopez et al. (arXiv:1307.7343).

## Published values near the candidates
`extra_checks.py external` compares the model with values typed from the sources cited in Sec. 5.7 of the paper
(density, Cp, viscosity, liquidus and melting data). They are not part of any training or calibration set.
