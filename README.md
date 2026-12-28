# FraudLens
### Graph-Enhanced Detection of Suspicious Online Reviews

FraudLens is an independent machine learning research project investigating whether graph-derived relationship features improve the detection of suspicious-review labels in the YelpChi benchmark dataset.

## Research Question

Can graph-derived review relationship features improve suspicious-review detection beyond conventional feature-based machine learning?

## Dataset

FraudLens uses the YelpChi benchmark dataset.

- 45,954 review instances
- 32 original numerical features
- 6,677 positive labels (14.53%)
- 39,277 negative labels (85.47%)
- Three relationship networks: RUR, RTR, and RSR

The dataset contains numerical features and graph relationships, but no raw review text. Labels are benchmark-provided suspicious-review labels, not independently verified real-world fraud.

**Data source:** [YelpChi dataset mirror](https://huggingface.co/datasets/Angelovevil/FraudYelp)

The dataset is not included in this repository. Place the extracted `YelpChi.mat` file in `data/raw/`.

## Methodology

### 1. Machine Learning Baselines

- Logistic Regression
- Random Forest
- XGBoost

### 2. Graph Feature Engineering

For each of the three relationship networks, 36 graph-derived features are constructed:

- Out-degree and log-transformed out-degree
- In-degree and log-transformed in-degree
- Mean original numerical features of connected neighbors

This produces 108 graph-derived features. The combined representation contains 140 features: 32 original and 108 graph-derived.

### 3. Experimental Design

- Original, graph-only, and combined feature comparisons
- Relation-wise ablation (RUR, RTR, RSR)
- Five-seed robustness evaluation
- Train-neighbor-only graph feature evaluation
- Prediction-level error analysis

## Key Experimental Results

Mean XGBoost performance across five stratified train-test splits in the train-neighbor-only evaluation:

| Metric | Original Features | Combined Features |
|---|---:|---:|
| Precision | 0.5719 | 0.6353 |
| Recall | 0.8363 | 0.8793 |
| F1 | 0.6792 | 0.7376 |
| ROC-AUC | 0.9393 | 0.9628 |
| PR-AUC | 0.7910 | 0.8554 |

Combined features achieved stronger mean performance across all reported metrics.

## Error Analysis

Prediction-level error analysis was conducted for the Combined XGBoost model across the same five train-neighbor-only splits.

| Prediction Type | Total Count |
|---|---:|
| True Negatives | 35,909 |
| False Positives | 3,371 |
| False Negatives | 806 |
| True Positives | 5,869 |

False positives accounted for approximately 80.7% of recorded errors, indicating that improving precision while retaining recall is an important direction for further investigation.

These are aggregated predictions across five overlapping test splits, not unique observations.

Detailed predictions, per-seed summaries, and confusion matrices are available in the `reports/` directory.

## Evaluation Protocol

Five stratified 80/20 splits are used with random seeds 21, 42, 63, 84, and 105.

In the train-neighbor-only protocol, neighbor aggregation uses training nodes as the neighbor pool. Test nodes can use their observed connections to training nodes. The full relationship graph is assumed to be observed; therefore, this is not a strictly inductive evaluation.

The classification threshold is fixed at 0.5. No test-set threshold optimization is performed.

## Repository Structure

- `src/` — Data loading, feature engineering, and experiment scripts.
- `reports/` — Experimental results, error-analysis outputs, and research summary.
- `data/` — Local dataset files (not tracked by Git).

For a detailed account of the methodology, experiments, findings, and limitations, see [`reports/research_summary.md`](reports/research_summary.md).

## Running Experiments

Install dependencies:

```bash
pip install -r requirements.txt
```

After placing `YelpChi.mat` in `data/raw/`, run experiments from the repository root:

```bash
python -m src.data_loader
python -m src.eda
python -m src.baseline
python -m src.graph_features
python -m src.graph_experiments
python -m src.relation_ablation
python -m src.robustness_experiment
python -m src.leakage_aware_experiment
python -m src.error_analysis
```

## Limitations

- Evaluation uses one benchmark dataset.
- Repeated random splits are not independent external validation.
- Benchmark labels do not establish confirmed real-world fraud.
- No raw review text classification is performed.
- The current approach uses engineered graph features with conventional classifiers, not a graph neural network.
- The train-neighbor-only protocol still assumes observed graph connectivity.

## Future Work

Potential directions include temporal evaluation, stricter inductive settings, external dataset validation, graph neural networks, probability calibration, and further investigation of false-positive patterns.

## Technologies

Python, NumPy, Pandas, SciPy, Scikit-learn, XGBoost, NetworkX, Streamlit, and Plotly.

## Author

**Rubab Shahzadi**

[GitHub Profile](https://github.com/RubabShahzadi)