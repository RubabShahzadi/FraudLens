# FraudLens: Graph-Enhanced Detection of Suspicious Online Reviews

**FraudLens** is an independent machine learning research project investigating whether graph-derived review relationship features can improve the detection of suspicious online reviews beyond conventional feature-based machine learning models.

<p align="center">

  **[Live Analytics Dashboard](https://fraudlens-analytics-rs.streamlit.app/)**
  ·
  **[GitHub Repository](https://github.com/RubabShahzadi/FraudLens)**

</p>

---

## Research Overview

Online review platforms can be affected by suspicious reviewing activities that undermine the reliability of user-generated feedback. Conventional machine learning models primarily rely on individual review features, potentially overlooking useful structural information encoded in relationships between reviews.

FraudLens explores whether combining original review features with graph-derived structural and neighborhood information can improve suspicious-review classification.

**Research Question**

> Can graph-derived review relationship features improve the detection of suspicious online reviews beyond conventional feature-based machine learning models?

## Key Findings

Experiments on the YelpChi benchmark indicate that combining original numerical features with graph-derived features improves classification performance compared with the original feature representation.

| Evaluation Metric | Original Features | Combined Features |
|---|---:|---:|
| Precision | 0.5719 | 0.6353 |
| Recall | 0.8363 | 0.8793 |
| F1-score | 0.6792 | 0.7376 |
| ROC-AUC | 0.9393 | 0.9628 |
| PR-AUC | 0.7910 | 0.8554 |

*Values represent mean performance across five random seeds under the train-neighbor-only evaluation protocol.*

**Key observations:**
- Combined graph and original features improved mean F1-score by approximately 5.84 percentage points.
- PR-AUC improved by approximately 6.44 percentage points.
- The combined representation achieved the strongest overall performance among the evaluated feature configurations.
- RUR-derived features provided the strongest individual relation-level improvement in the ablation experiments.
- Graph-only features performed worse than the original feature representation, suggesting that graph information is most useful when combined with conventional review features.

## Dataset

FraudLens uses the **YelpChi benchmark dataset**, distributed through the DGL benchmark ecosystem.

| Dataset Characteristic | Value |
|---|---:|
| Review nodes | 45,954 |
| Original numerical features | 32 |
| Suspicious-review labels | 6,677 |
| Non-suspicious-review labels | 39,277 |
| Positive class proportion | 14.53% |
| Relationship networks | 3 |

The dataset contains three review relationship networks:

- RUR
- RTR
- RSR

The benchmark provides pre-existing suspicious-review labels. These labels are used as classification targets and should not be interpreted as independently verified real-world fraud cases.

**Dataset limitation:** Raw review text is not used in this project. The experiments focus on numerical review features and graph relationships.

## Methodology

### 1. Original Feature Representation

The original dataset provides 32 numerical features describing individual reviews.

### 2. Graph Feature Engineering

Three relationship networks are used to extract structural and neighborhood information.

For each network, 36 graph-derived features are calculated:

- Out-degree
- Log-transformed out-degree
- In-degree
- Log-transformed in-degree
- Mean aggregation of 32 original numerical features across neighboring nodes

This produces:

| Feature Representation | Number of Features |
|---|---:|
| Original features | 32 |
| RUR-derived features | 36 |
| RTR-derived features | 36 |
| RSR-derived features | 36 |
| All graph-derived features | 108 |
| Combined representation | 140 |

The graph-derived features are handcrafted structural and neighborhood aggregation features. This implementation does not use a Graph Neural Network (GNN).

### 3. Machine Learning Models

The project evaluates three conventional machine learning classifiers:

- Logistic Regression
- Random Forest
- XGBoost

Experiments compare original features, graph-only features, individual relation-based feature groups, and combined representations.

### 4. Experimental Evaluation

The evaluation includes:

- Baseline model comparison
- Original versus graph-only versus combined feature analysis
- Relation-wise ablation experiments
- Five-seed robustness evaluation
- Train-neighbor-only evaluation
- Confusion matrix and error analysis

A fixed classification threshold of 0.5 is used throughout the reported experiments.

### 5. Train-Neighbor-Only Evaluation

An additional evaluation protocol restricts graph feature aggregation for training nodes to training-node neighbors. Test nodes may use observed connections to training nodes when constructing their graph-derived features.

This is a train-neighbor-only, transductive-style evaluation setting rather than a fully inductive evaluation. It assumes the relevant graph connectivity is observable.

## Error Analysis

The project also examines false positives and false negatives under the train-neighbor-only evaluation.

Aggregated across five overlapping test splits:

| Error Analysis | Count |
|---|---:|
| True Negatives | 35,909 |
| False Positives | 3,371 |
| False Negatives | 806 |
| True Positives | 5,869 |

The model demonstrates relatively high recall, but false positives remain an important limitation.

These counts represent predictions across five overlapping test splits, not unique observations. Therefore, they should not be interpreted as counts of distinct misclassified reviews.

## Interactive Analytics Dashboard

Explore the experimental results through the deployed Streamlit application:

**[Launch FraudLens Dashboard](https://fraudlens-analytics-rs.streamlit.app/)**

The dashboard provides:

- Research overview and dataset statistics
- Dataset exploration
- Model performance comparisons
- Graph feature analysis
- Error analysis
- Research findings and experimental summaries

## Repository Structure

```text
FraudLens/
│
├── app/
│   └── dashboard.py
│
├── data/
│
├── reports/
│   ├── baseline_results.csv
│   ├── feature_statistics.csv
│   ├── graph_experiment_results.csv
│   ├── relation_ablation_results.csv
│   ├── robustness_seed_results.csv
│   ├── robustness_summary.csv
│   ├── leakage_aware_seed_results.csv
│   ├── leakage_aware_summary.csv
│   ├── error_analysis_predictions.csv
│   ├── error_analysis_summary.csv
│   ├── error_analysis_confusion_matrices.csv
│   └── research_summary.md
│
├── src/
│   ├── baseline.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── error_analysis.py
│   ├── graph_experiments.py
│   ├── graph_features.py
│   ├── leakage_aware_experiment.py
│   ├── relation_ablation.py
│   ├── robustness_experiment.py
│   │
│   ├── features/
│   ├── models/
│   └── visualization/
│
├── requirements.txt
└── README.md
```

## Getting Started

### Requirements

- Python 3.10+
- pip
- Git

### Installation

Clone the repository:

```bash
git clone https://github.com/RubabShahzadi/FraudLens.git
cd FraudLens
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Run the Analytics Dashboard

```bash
streamlit run app/dashboard.py
```

### Run Experiments

The following commands execute the corresponding project experiments:

```bash
python -m src.eda
python -m src.baseline
python -m src.graph_experiments
python -m src.relation_ablation
python -m src.robustness_experiment
python -m src.leakage_aware_experiment
python -m src.error_analysis
```

The dataset must be downloaded and placed in the expected location under `data/` before running the experiments.

## Technologies

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Graph Analysis:** NetworkX
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Dashboard:** Streamlit

## Limitations and Future Work

Although the experimental findings are promising, several limitations remain:

- Evaluation is conducted on a single benchmark dataset.
- Dataset-provided labels are not independently verified real-world fraud labels.
- Raw review text and linguistic information are not incorporated.
- The current approach uses handcrafted graph-derived features rather than learned graph representations.
- The train-neighbor-only protocol is not a fully inductive evaluation.
- Further validation across independent datasets and alternative graph-learning approaches is needed.
- False-positive reduction and threshold calibration warrant additional investigation.

Future work may explore graph neural networks, temporal relationship modeling, cross-dataset validation, and more comprehensive evaluation of generalization.

## Research Summary

For detailed experimental results, methodology, and analysis, see:

[`reports/research_summary.md`](reports/research_summary.md)

## Author

**Rubab Shahzadi**

Software Developer · AI Engineer · Computer Science Educator

- GitHub: [@RubabShahzadi](https://github.com/RubabShahzadi)
- Project: [FraudLens](https://github.com/RubabShahzadi/FraudLens)
- Live Dashboard: [fraudlens-analytics-rs.streamlit.app](https://fraudlens-analytics-rs.streamlit.app/)

---

*FraudLens is an independent machine learning research project developed for experimental investigation of graph-enhanced suspicious online review detection. It is a research prototype, not a production fraud verification system.*
