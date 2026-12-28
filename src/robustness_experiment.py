import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from xgboost import XGBClassifier

from src.data_loader import load_yelpchi
from src.graph_features import extract_graph_features


SEEDS = [21, 42, 63, 84, 105]


def build_xgboost(y_train):
    positive = np.sum(y_train == 1)
    negative = np.sum(y_train == 0)

    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=negative / positive,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )


def main():
    print("Loading YelpChi...")
    X, y, relations = load_yelpchi()

    print("Extracting graph features...")
    G = extract_graph_features(X, relations)

    feature_sets = {
        "Original": X,
        "Original + RUR": np.hstack([
            X,
            extract_single_relation(X, relations["net_rur"])
        ]),
        "Original + RSR": np.hstack([
            X,
            extract_single_relation(X, relations["net_rsr"])
        ]),
        "Combined": np.hstack([X, G]),
    }

    results = []

    for seed in SEEDS:
        print(f"\n========== RANDOM SEED {seed} ==========")

        train_idx, test_idx = train_test_split(
            np.arange(len(y)),
            test_size=0.20,
            random_state=seed,
            stratify=y,
        )

        y_train = y[train_idx]
        y_test = y[test_idx]

        for feature_name, features in feature_sets.items():
            print(f"\n{feature_name}")

            model = build_xgboost(y_train)

            model.fit(
                features[train_idx],
                y_train,
            )

            predictions = model.predict(
                features[test_idx]
            )

            probabilities = model.predict_proba(
                features[test_idx]
            )[:, 1]

            metrics = {
                "Seed": seed,
                "Feature_Set": feature_name,
                "Precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "F1": f1_score(
                    y_test, predictions, zero_division=0
                ),
                "ROC_AUC": roc_auc_score(
                    y_test, probabilities
                ),
                "PR_AUC": average_precision_score(
                    y_test, probabilities
                ),
            }

            results.append(metrics)

            print(
                f"F1={metrics['F1']:.4f}, "
                f"ROC-AUC={metrics['ROC_AUC']:.4f}, "
                f"PR-AUC={metrics['PR_AUC']:.4f}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "reports/robustness_seed_results.csv",
        index=False,
    )

    summary = (
        results_df.groupby("Feature_Set")[
            ["Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
        ]
        .agg(["mean", "std"])
    )

    summary.to_csv(
        "reports/robustness_summary.csv"
    )

    print("\n========== ROBUSTNESS SUMMARY ==========")
    print(summary.round(4).to_string())

    print("\nSaved:")
    print("reports/robustness_seed_results.csv")
    print("reports/robustness_summary.csv")


def extract_single_relation(X, matrix):
    adjacency = matrix.tocsr(copy=True)
    adjacency.data[:] = 1.0
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()

    out_degree = np.asarray(
        adjacency.sum(axis=1)
    ).ravel()

    in_degree = np.asarray(
        adjacency.sum(axis=0)
    ).ravel()

    neighbor_sum = adjacency @ X

    neighbor_mean = np.zeros_like(
        neighbor_sum,
        dtype=np.float32
    )

    np.divide(
        neighbor_sum,
        out_degree[:, None],
        out=neighbor_mean,
        where=out_degree[:, None] > 0
    )

    structural = np.column_stack([
        out_degree,
        np.log1p(out_degree),
        in_degree,
        np.log1p(in_degree),
    ]).astype(np.float32)

    return np.hstack([structural, neighbor_mean])


if __name__ == "__main__":
    main()
