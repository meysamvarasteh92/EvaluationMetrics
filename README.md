# Counterfactual Explanations for Recommendation: Are We Hitting the Target?

Code for the short paper *"Counterfactual Explanations for Recommendation: Are We Hitting the Target?"*

Perturbation-based fidelity metrics for recommender explanations (POS@K, DEL, INS, CDCG) only check what happens to the **target** item when the explanation is removed from the user's history. They ignore what happens to the **rest of the recommendation list**, so an explanation that reshuffles the whole list gets the same credit as one that moves only the target. This repository implements the conventional metrics, their non-target counterparts, and the **list-aware** metrics proposed in the paper, which credit an explanation only when its effect is specific to the target.

## Metrics

For each test user, the target t is the top-1 recommendation. For explanation sizes K<sub>e</sub> = 1, …, π, the K<sub>e</sub> most important history items are removed (or kept alone) and the top-K list is recomputed.

| Conventional metric | List-aware refinement | An explanation succeeds when… |
|---|---|---|
| POS@K | **Counterfactual Validity** | the target leaves the top-K **and** the rest of the list stays similar (RBO ≥ τ) |
| DEL | **Necessity** | removing the explanation lowers the target's score more than the average non-target score |
| INS | **Sufficiency** | keeping only the explanation preserves the target's score more than the average non-target score |
| CDCG | **Rank Degradation** | the target drops in rank more than the average non-target item |

Each list-aware metric is reported as a coverage (share of users where the target is affected more than the non-targets) and a gap Δ (mean non-target effect minus target effect). Definitions are in `evaluate_metrics.ipynb`, next to the code.

Default settings (`config.py`): K = 20, π = 10, τ = 0.7, c = 5, RBO persistence p = 0.9.

## Experimental setup

- **Datasets:** ML-1M, Yahoo! Music, Pinterest
- **Recommenders:** MF and VAE (MF is called `MLP` in the code and checkpoint names)
- **Explainers:** Jaccard, Cosine (similarity-based); LIME, SHAP (post-hoc); ACCENT, SPINRec, LXR (counterfactual)

The paper reports ML-1M with MF. Results for the other datasets and for VAE are produced by the same notebooks and reported under [Additional results](#additional-results).

## Repository structure

```
config.py                        paths, dataset sizes, checkpoint names, metric hyperparameters
recommenders_architecture.ipynb  MF and VAE model definitions
help_functions.ipynb             ranking utilities (top-K list, target item)
lime.ipynb                       LIME for recommendation
generate_explanations.ipynb      step 1: explanation dictionaries for every explainer
evaluate_metrics.ipynb           step 2: conventional, non-target and list-aware metrics
results.ipynb                    step 3: tables and target vs. non-target figure
data/                            preprocessed datasets and explanation dictionaries (not tracked)
checkpoints/                     trained recommenders and LXR explainers (not tracked)
results/                         metric pickles, tables and figures (created by the notebooks)
```

The notebooks import each other with the [`ipynb`](https://pypi.org/project/ipynb/) package, so run them from the repository root.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.10.

## Reproducing the results

1. **Generate explanations.** Open `generate_explanations.ipynb`, set `data_name` and `recommender_name`, and run all cells. This writes `data/<dataset>/<recommender>_<explainer>_expl_dict.pkl` for Jaccard, Cosine, LIME, SHAP, ACCENT and LXR.
   SPINRec explanations are generated with the authors' implementation and saved in the same format: `{user_id: [(history_item, score), ...]}`, most important first, as `data/<dataset>/<recommender>_spinrec_expl_dict.pkl`.
2. **Compute the metrics.** Run `evaluate_metrics.ipynb` with the same `data_name` and `recommender_name`. For every explainer it writes `results/<dataset>/<recommender>_<explainer>_metrics.pkl`, a dict mapping each metric to its values for K<sub>e</sub> = 1, …, π.
3. **Tables and figures.** Run `results.ipynb` to build the comparison table (CSV) and the target vs. non-target scatter plot (PDF) in `results/<dataset>/`. The tables we obtained are listed under [Additional results](#additional-results).

## Additional results

Due to the page limit, the paper reports results only for ML-1M with MF. Here we provide results on more datasets and backbones.

### MF

#### ML-1M

| Explainer | Validity Cov | Necessity Cov | Necessity Δ | Sufficiency Cov | Sufficiency Δ | Rank Degr. Cov | Rank Degr. Δ |
|---|---|---|---|---|---|---|---|
| Cosine | 0.005 | 0.48 | 0.02 | 0.83 | 0.13 | 0.38 | 0.03 |
| Jaccard | 0.005 | **0.54** | **0.04** | **0.87** | **0.15** | 0.41 | 0.04 |
| ACCENT | 0.000 | 0.17 | -0.10 | 0.56 | -0.03 | 0.28 | -0.02 |
| SHAP | 0.001 | 0.33 | -0.03 | 0.72 | 0.05 | 0.28 | 0.00 |
| LIME | 0.003 | 0.40 | 0.02 | 0.82 | 0.10 | 0.54 | 0.10 |
| LXR | **0.010** | 0.43 | 0.02 | 0.80 | 0.10 | 0.57 | 0.10 |
| SPINRec | **0.010** | 0.47 | 0.03 | 0.83 | 0.11 | **0.64** | **0.13** |

#### Yahoo! Music

| Explainer | Validity Cov | Necessity Cov | Necessity Δ | Sufficiency Cov | Sufficiency Δ | Rank Degr. Cov | Rank Degr. Δ |
|---|---|---|---|---|---|---|---|
| Cosine | 0.001 | 0.46 | 0.02 | 0.61 | 0.06 | 0.80 | 0.16 |
| Jaccard | **0.005** | 0.46 | 0.02 | 0.61 | 0.06 | 0.81 | 0.15 |
| ACCENT | 0.000 | 0.39 | -0.02 | 0.53 | 0.00 | 0.65 | 0.10 |
| SHAP | 0.000 | 0.39 | -0.002 | 0.55 | 0.05 | 0.63 | 0.09 |
| LIME | 0.000 | 0.47 | 0.02 | 0.61 | 0.05 | 0.77 | 0.15 |
| LXR | 0.001 | 0.54 | 0.03 | 0.60 | 0.03 | 0.83 | **0.18** |
| SPINRec | 0.001 | **0.56** | **0.06** | **0.62** | **0.07** | **0.84** | **0.18** |

#### Pinterest

| Explainer | Validity Cov | Necessity Cov | Necessity Δ | Sufficiency Cov | Sufficiency Δ | Rank Degr. Cov | Rank Degr. Δ |
|---|---|---|---|---|---|---|---|
| Cosine | **0.005** | 0.43 | **0.01** | 0.79 | **0.05** | 0.82 | 0.14 |
| Jaccard | **0.005** | 0.44 | **0.01** | **0.80** | **0.05** | 0.81 | 0.13 |
| ACCENT | 0.000 | 0.24 | -0.003 | 0.44 | 0.001 | 0.59 | 0.08 |
| SHAP | 0.000 | 0.24 | -0.003 | 0.44 | 0.001 | 0.59 | 0.08 |
| LIME | 0.000 | 0.35 | 0.00 | 0.52 | 0.001 | 0.63 | 0.08 |
| LXR | 0.0005 | 0.43 | **0.01** | 0.77 | 0.04 | 0.84 | **0.16** |
| SPINRec | 0.001 | **0.45** | **0.01** | 0.77 | 0.04 | **0.85** | **0.16** |

### VAE

#### ML-1M

| Explainer | Validity Cov | Necessity Cov | Necessity Δ | Sufficiency Cov | Sufficiency Δ | Rank Degr. Cov | Rank Degr. Δ |
|---|---|---|---|---|---|---|---|
| Jaccard | 0.002 | **0.94** | 0.18 | **0.82** |  | 0.67 | **0.12** |
| ACCENT | 0.000 | 0.73 | 0.07 | 0.48 | 0.15 | 0.42 | 0.04 |
| SHAP | 0.000 | 0.59 | 0.02 | 0.33 | -0.06 | 0.45 | 0.04 |
| LIME | 0.000 | 0.85 | 0.12 | 0.63 | **0.37** | 0.60 | 0.08 |
| LXR | **0.005** | 0.91 | 0.18 | 0.78 |  | 0.67 | **0.12** |
| SPINRec | 0.001 | 0.93 | **0.19** | 0.78 | 0.25 | **0.68** | 0.11 |

#### Yahoo! Music

| Explainer | Validity Cov | Necessity Cov | Necessity Δ | Sufficiency Cov | Sufficiency Δ | Rank Degr. Cov | Rank Degr. Δ |
|---|---|---|---|---|---|---|---|
| Cosine | 0.001 | **0.91** | **0.31** | **0.57** | **0.86** | **0.83** | 0.18 |
| Jaccard | 0.002 | **0.91** | 0.30 | **0.57** | 0.84 | 0.82 | 0.18 |
| ACCENT | 0.000 | 0.71 | 0.12 | 0.29 | -0.01 | 0.61 | 0.09 |
| SHAP | 0.000 | 0.68 | 0.10 | 0.27 | -0.03 | 0.63 | 0.10 |
| LIME | 0.000 | 0.77 | 0.16 | 0.40 | 0.15 | 0.68 | 0.12 |
| LXR | **0.003** | 0.89 | 0.30 | 0.54 | 0.76 | 0.81 | **0.19** |
| SPINRec | **0.003** | 0.89 | 0.30 | 0.54 | 0.76 | 0.81 | **0.19** |
