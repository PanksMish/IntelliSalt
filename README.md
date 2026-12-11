# IntelliSalt

Code and data for the paper by P. Mishra, S. Okuhara, P. Gandhre and L. Muhmood (manuscript submitted to *Energy*).
Repository: https://github.com/PanksMish/IntelliSalt

Physics-anchored machine-learning prediction of molten-salt thermophysical properties as temperature equations,
with uncertainty-screened candidate mixtures for thermal energy storage.

Density and viscosity are zero-fit ideal mixing times exp(Extra-Trees correction) (`intellisalt/selected.py`).
Cp and k are mass-additive with fitted scales. The earlier fitted pair-interaction model is kept as a comparator
("Physics-structured" in result files, "Pair-term fit" in the paper).

| property | form returned |
|---|---|
| density | rho = a - b*T |
| viscosity | ln mu = A + B/T |
| specific heat | Cp = c0 + c1*T |
| thermal conductivity | k = k0 + k1*T |

Each result carries a validity window and, where data allow, the held-out median and 90th-percentile error of the
salt family. These are descriptive statistics, not coverage intervals.

## Quick start

```bash
pip install -r requirements.txt
python predict_equations_demo.py
```

```python
from eq_model import load_model, predict_equations, evaluate
w  = load_model()   # reads results_be/eq_model.pkl (only load pickles you built or trust) and refits the forests
eq = predict_equations(w, {'NaNO3': 0.6, 'KNO3': 0.4})    # mole fractions or mol%
print(eq['T_range_K'], eq['liquidus_basis'], eq['heldout_median_pct'], eq['heldout_p90_pct'])
print(evaluate(eq, 'viscosity', 600.0))                    # mPa s
```

## Reproduce the paper

```bash
bash reproduce.sh --quick   # ingest, train, equations, figures from shipped results
bash reproduce.sh           # also reruns all evaluation (slow)
```

| script | produces | paper |
|---|---|---|
| `revision_eval.py rho / mu` | baselines, model elements, paired tests | Tables 2, 4; Figs 3-5 |
| `chemsys_eval.py` | whole salt combinations held out | Table 5 |
| `revision_eval.py transfer` | literature set, 2->3 salts, leave-one-salt-out | Table 7, Fig 6 |
| `mstdb_compare.py` | comparison with published MSTDB-TP excess terms | Table 9 |
| `revision_eval.py equations` | equation-vs-model error | Sec 5.5 |
| `eval_cpk.py`, `eval_lit_baselines.py` | Cp and k | Table 3, Figs 4, 8 |
| `extra_checks.py nist` | linear mixing, mixtures only, bootstrap intervals, per-system errors | Table 2, Sec 5.1 |
| `extra_checks.py gp` | Gaussian-process baseline in all tests | Tables 2, 4, 5, 7 |
| `extra_checks.py literature` | errors by source, Cp/k source held out, storage-salt benchmarks | Tables 3, 6, 8 |
| `extra_checks.py design` | bound calibration, simple margins, storage temperatures, screen sensitivity | Sec 5.6, Table 12 |
| `extra_checks.py external` | published values near the candidates, lithium raw-material cost, 708 K sensitivity | Sec 5.7, Tables 13, 14 |
| `extra_checks.py scenarios` | screen re-run with measured binary liquidus, Li liquidus offset, 708 K and 803 K limits | Table 15 |
| `extra_checks.py coauthor` | DSC/TGA metrics of `data/coauthor_dsc_tga.xlsx` (DSC and TGA curves measured by the authors) against the ideal liquidus estimate | Sec 5.8, Table 16, Fig 10 |
| `predict_equations_demo.py` | example equations | Table 10, Fig 7 |
| `run_design.py`, `run_al.py` | screening, active learning | Table 11, Fig 9 |
| `scripts/make_figs.py figures` | all figures | |
| `tune_round1.py rho / mu`, `tune_round2.py` | model-selection record (tuning seeds only) | Sec 4.1 |

Tuning used CV seeds 0-2; reported results use seeds 11-13. The second selection round was designed after results
on the reported splits of the earlier model had been seen, so they are not an untouched test. CPU only. Small numerical differences across library
versions are possible.

## Known limits

See the paper's limitations: pure-salt anchors in `intellisalt/chem.py` are rounded handbook-type values that have
not been audited; the ideal liquidus estimate is rough; four- and five-salt viscosity is poorly predicted; literature-set
viscosity is no better than the best baselines; fitted Cp and k do not transfer to a source left out of training
(the table sum is better); a Gaussian process on the same base matches density and viscosity on held-out compositions; unseen
salts are predicted no better than by ideal mixing.

## Licence

Code: MIT (`LICENSE`). Data keep the licences of their sources (`DATA.md`).
