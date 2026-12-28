# FraudLens: Research Summary

## 1. Abstract

FraudLens investigates whether graph-derived relationship features can improve suspicious-review detection beyond conventional numerical feature-based machine learning. Using the YelpChi benchmark dataset, the project evaluates traditional classifiers, engineered graph features, relationship-specific ablation experiments, multi-seed robustness, and a train-neighbor-only evaluation protocol.

Experimental findings indicate that combining original numerical features with graph-derived features improves classification performance compared with using original features alone. The results suggest that review relationship information can provide complementary predictive signals in this benchmark setting.

## 2. Research Question

Can graph-derived review relationship features improve the detection of benchmark-labeled suspicious reviews beyond conventional feature-based machine learning models?

## 3. Dataset

The experiments use the YelpChi benchmark dataset.

| Dataset characteristic | Value |
|---|---:|
| Review instances | 45,954 |
| Original numerical features | 32 |
| Negative labels | 39,277 |
| Positive labels | 6,677 |
| Positive-label proportion | 14.53% |
| Relationship networks | 3 |

The three relationship networks are:

- RUR
- RTR
- RSR

The dataset contains numerical features and relationship matrices, but no raw review text. Therefore, this research does not perform text-based review classification.

The labels are treated as benchmark-provided suspicious-review labels, not independently verified real-world fraud.

## 4. Methodology

### 4.1 Exploratory Data Analysis

Initial analysis examined dataset dimensions, class distribution, feature quality, and graph connectivity.

No missing, infinite, or constant values were identified in the original feature matrix.

### 4.2 Baseline Models

Three conventional machine learning classifiers were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

The baseline models used the 32 original numerical features.

### 4.3 Graph Feature Engineering

For each relationship network, 36 graph-derived features were constructed:

- Out-degree
- Log-transformed out-degree
- In-degree
- Log-transformed in-degree
- Mean of connected neighbors' original numerical features

Across three networks, this produced 108 graph-derived features.

Three feature configurations were investigated:

| Configuration | Number of features |
|---|---:|
| Original | 32 |
| Graph-only | 108 |
| Combined | 140 |

The combined representation integrates original numerical information with graph-derived structural and neighborhood information.

### 4.4 Relation-wise Ablation

The contribution of each relationship network was examined by combining its graph features with the original numerical features.

### 4.5 Multi-seed Evaluation

Five stratified 80/20 train-test splits were evaluated using random seeds:

21, 42, 63, 84, and 105.

### 4.6 Train-Neighbor-Only Evaluation

An additional evaluation restricted graph-neighbor aggregation to training nodes.

Test nodes could use their observed connections to training nodes, but test nodes were not used as neighbors when constructing training-node features.

This protocol assumes that the relationship graph is observed and available. It is not a strictly inductive evaluation.

## 5. Experimental Results

### 5.1 Initial Feature Configuration Comparison

XGBoost results on the initial seed-42 experiment:

| Feature configuration | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Original | 0.5850 | 0.8330 | 0.6873 | 0.9422 | 0.7909 |
| Graph-only | 0.3077 | 0.8427 | 0.4508 | 0.8488 | 0.4958 |
| Combined | 0.6809 | 0.8869 | 0.7703 | 0.9683 | 0.8739 |

Graph-only features performed worse than the original features, while combining both representations produced the strongest results.

### 5.2 Relation-wise Ablation

Initial seed-42 XGBoost results:

| Feature configuration | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Original | 0.6873 | 0.9422 | 0.7909 |
| Original + RUR | 0.7380 | 0.9600 | 0.8395 |
| Original + RTR | 0.6927 | 0.9416 | 0.7966 |
| Original + RSR | 0.7213 | 0.9530 | 0.8286 |
| Original + All Relations | 0.7703 | 0.9683 | 0.8739 |

RUR provided the strongest individual relationship contribution in this experiment. Combining all three relationship networks achieved the strongest overall performance.

### 5.3 Five-seed Robustness Evaluation

Mean and standard deviation across five random splits:

| Metric | Original Features | Combined Features |
|---|---:|---:|
| Precision | 0.5719 ± 0.0133 | 0.6577 ± 0.0156 |
| Recall | 0.8363 ± 0.0116 | 0.8923 ± 0.0099 |
| F1 | 0.6792 ± 0.0119 | 0.7572 ± 0.0116 |
| ROC-AUC | 0.9393 ± 0.0040 | 0.9666 ± 0.0024 |
| PR-AUC | 0.7910 ± 0.0094 | 0.8704 ± 0.0032 |

Combined features achieved stronger mean results across all five reported metrics.

### 5.4 Train-Neighbor-Only Evaluation

Mean and standard deviation across five splits:

| Metric | Original | Original + RUR | Original + RSR | Combined |
|---|---:|---:|---:|---:|
| Precision | 0.5719 ± 0.0133 | 0.6007 ± 0.0141 | 0.6050 ± 0.0095 | 0.6353 ± 0.0143 |
| Recall | 0.8363 ± 0.0116 | 0.8878 ± 0.0087 | 0.8463 ± 0.0110 | 0.8793 ± 0.0130 |
| F1 | 0.6792 ± 0.0119 | 0.7164 ± 0.0106 | 0.7055 ± 0.0069 | 0.7376 ± 0.0129 |
| ROC-AUC | 0.9393 ± 0.0040 | 0.9564 ± 0.0044 | 0.9494 ± 0.0038 | 0.9628 ± 0.0032 |
| PR-AUC | 0.7910 ± 0.0094 | 0.8283 ± 0.0109 | 0.8238 ± 0.0056 | 0.8554 ± 0.0068 |

The combined configuration achieved the strongest mean F1, ROC-AUC, and PR-AUC among the evaluated configurations.

Compared with original features, combined features improved mean F1 by 0.0584 and mean PR-AUC by 0.0644.

## 6. Discussion

The experiments indicate that graph-derived features can complement conventional numerical features for suspicious-review classification on YelpChi.

Graph-only features were not sufficient to outperform the original feature representation. However, combining structural and neighborhood information with original numerical features consistently improved the reported results.

The relation-wise experiments suggest that different relationship networks contribute unequally. RUR provided the strongest individual contribution in the initial ablation, while combining all three networks achieved the strongest overall performance.

The train-neighbor-only experiment further examines the contribution of graph information when neighbor aggregation is restricted to training nodes. Its results remain stronger than the original-feature baseline across the reported mean metrics.

These findings are encouraging but remain specific to the dataset and experimental protocols used.

### 6.1 Error Analysis

An error analysis was conducted using the Combined XGBoost model under the train-neighbor-only evaluation protocol across five stratified random splits.

The model produced the following aggregate prediction counts across the five evaluations:

| Prediction Type | Count |
|---|---:|
| True Negatives | 35,909 |
| False Positives | 3,371 |
| False Negatives | 806 |
| True Positives | 5,869 |

The model demonstrated relatively high recall, identifying a substantial proportion of benchmark-positive instances. However, false positives represented approximately 80.7% of all recorded errors across the five evaluations.

This indicates a precision-recall trade-off: the model identifies many suspicious-review candidates but also incorrectly flags a considerable number of negative instances.

These counts represent repeated test-set evaluations across overlapping random splits, not unique observations. Further investigation of threshold selection, calibration, and false-positive patterns could help improve the balance between precision and recall.

The prediction-level results and confusion matrices are available in the `reports/` directory.

## 7. Limitations

1. Experiments use only one benchmark dataset.
2. Five random splits are repeated evaluations on the same dataset, not independent external validation.
3. Benchmark labels may contain noise and do not establish confirmed real-world fraud.
4. Raw review text is unavailable; no NLP-based classification is performed.
5. The project uses engineered graph features with conventional classifiers, not a graph neural network.
6. The train-neighbor-only protocol assumes that the observed relationship graph is available and does not establish strict inductive generalization.
7. The reported experiments use a fixed classification threshold of 0.5; no test-set threshold optimization is claimed.

## 8. Future Research Directions

Potential extensions include:

- Evaluation on additional review-fraud datasets.
- Temporal and stricter inductive evaluation protocols.
- Graph neural network comparisons.
- Detailed false-positive and false-negative analysis.
- Investigation of feature importance and model interpretability.
- Evaluation under changing or incomplete relationship networks.

## 9. Conclusion

FraudLens provides an experimental investigation of graph-enhanced suspicious-review detection using the YelpChi benchmark.

Across the reported experiments, combining original numerical features with graph-derived relationship features improved classification performance over the original-feature baseline. The findings support further investigation into graph-based behavioral and relationship signals for online review abuse detection.

The results should be interpreted as benchmark-specific experimental evidence rather than proof of generalization to real-world platforms.

## 10. Technologies

Python, NumPy, Pandas, SciPy, Scikit-learn, XGBoost, NetworkX, and related data-analysis tools.

## Author

**Rubab Shahzadi**

GitHub: https://github.com/RubabShahzadi/FraudLens