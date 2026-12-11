**Self-Evolving Universities: A Continual Learning Digital Twin and Multi-Agent Reasoning Framework for Adaptive Institutional Intelligence**

Keywords: digital twin, continual learning, concept drift, multi-agent systems, Nash bargaining, higher education, resource allocation


**Overview**
The repository contains synthetic data. No student, staff or institutional records were used, so no ethics approval was required. The simulator is not calibrated to any real university.

The Self-Evolving University (SEU) framework is a closed loop that plans a university's budget each term and learns from the outcome. It has three parts:
1. **A continual-learning digital twin.** Regime-memory recursive Bayes (RMRB) works out which operating regime the university is in from each term's data. It updates only the matching expert, opens a new expert when none fits, and recalls a stored one when its regime returns. It keeps summary statistics, not student records.

2. **Multi-agent deliberation.** Five role agents (academic, student success, research, finance, and equity and wellbeing) negotiate the budget. They solve a Nash bargaining problem by exchanging proposals and prices (consensus ADMM). The agents are mathematical optimizers, not language models, so every run is reproducible.
   
3. **A governance layer.** A funding floor, a move limit on budget changes, and formula funding as the fallback.
The framework is tested on UniSim, a synthetic university whose hidden regimes (stable, digital shift, cost of living, AI disruption) recur at unpredictable times. UniSim uses different equations from the twin, so the twin cannot succeed by copying the simulator.


## Quick start

Developed with Python 3.13.

```bash
pip install -r requirements.txt
python -m pytest -q tests     # a few seconds
./run_all.sh                  # full study, about 45 minutes on 2 cores
```

To redraw the tables and figures from the stored results only:

```bash
cd scripts && python 06_analysis.py && python 07_figures.py
```

One closed-loop run from Python, started in the repository root:

```python
from seu.loop import run
r = run(seed=0, twin="rmrb", rule="nash")
print(r["U"].mean(0))         # five stakeholder indices, averaged over 60 terms
```

## Layout

| Path | Contents |
|---|---|
| `seu/sim.py` | UniSim, the synthetic university (Section 6, Table 2) |
| `seu/twin.py` | RMRB twin and linear baselines (Section 4, Algorithm 1) |
| `seu/agents.py` | Agents, Nash negotiation by ADMM, other coordination rules (Section 5, Algorithm 2) |
| `seu/mlp.py` | Neural baselines: fine-tuning, EWC, replay |
| `seu/loop.py` | Closed loop and scoring |
| `scripts/` | Numbered experiment scripts |
| `tests/` | Solver against SciPy, recursive against batch posterior, memory isolation, reproducibility |
| `data/`, `results/`, `figures/` | Synthetic data, stored outputs, paper figures |

## Where each result comes from

| Paper | Script | Output in `results/` |
|---|---|---|
| Table 3, Figure 2 | `02_prediction.py` | `prediction_terms.csv.gz`, `regime_identification.csv` |
| Tables 4 to 6, Figures 3 and 4 | `03_closed_loop.py` | `closed_loop.csv`, `trajectory.csv` |
| Figure 5a, Section 8.5 | `04_robustness.py` | `robustness.csv` |
| Figure 5b, Section 8.6 | `05_scaling.py` | `scaling.csv`, `admm_trace.csv` |
| Hyper-parameters | `01_tune.py`, `02_prediction.py --tune` | `tuning.csv`, `tuning_neural.csv` |
| Intervals and tests | `06_analysis.py` | `table_*.csv`, `summary.json` |

Seeds 1000 to 1009 were used for tuning and seeds 0 to 29 for evaluation.

## Reproducibility

Runs are deterministic on one machine. Linear-algebra kernels differ between processors in the last floating-point digit, and the discrete steps in the loop (head counts, thresholds) can amplify this for twins that learn from very few terms. We repeated the 210 runs behind the seven learned twins of Table 4 with OpenBLAS's `Haswell` kernels instead of the automatically chosen ones:

- All runs of `rmrb`, `labels`, `static` and `cumulative` matched the stored results.
- 23 runs of `forget`, `reset` and `window` changed, by at most 0.20 points.
- No 30-seed mean moved by more than 0.005 points.

## Data

`data/programme_terms.csv` has 18,720 rows (30 seeds x 78 terms x 8 programmes) from logged operation with randomly varied allocations. The 18 history terms are the ones every twin is pretrained on. The experiments simulate their own streams from the same seeds, so the evaluation terms in this file illustrate the process and are not the exact draws scored in Table 3.

| Column | Meaning |
|---|---|
| `seed`, `term`, `phase` | Run, term index, `history` or `evaluation` |
| `regime` | Hidden regime; never shown to the twin |
| `programme`, `enrolment`, `cost_weight`, `research_intensity` | Programme descriptors |
| `spend_*` | Budget allocated to each channel, in cost units |
| `quality`, `research`, `digital`, `wellbeing` | Stocks at the start of the term |
| `next_*` | Stocks at the end of the term |
| `retained` | Students retained into the next term |

`data/students_seed00.csv.gz` holds the 118,453 student-term records of seed 0: standardised preparation, engagement, work hours and platform activity, two indicators (`disadvantaged`, `first_year`) and `retained`. Run `python 00_generate_data.py --all-students` in `scripts/` to write the other seeds.

## Licence
