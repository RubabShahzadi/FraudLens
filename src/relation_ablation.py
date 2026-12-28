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


def extract_relation_features(X, matrix):
    adjacency = matrix.tocsr(copy=True)
    adjacency.data[:] = 1.0
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()

    out_degree = np.asarray(adjacency.sum(axis=1)).ravel()
    in_degree = np.asarray(adjacency.sum(axis=0)).ravel()

    neighbor_sum = adjacency @ X
    neighbor_mean = np.zeros_like(neighbor_sum, dtype=np.float32)

    np.divide(
        neighbor_sum,
        out_degree[:, None],
        out=neighbor_mean,
        where=out_degree[:, None] > 0,
    )

    structural = np.column_stack([
        out_degree,
        np.log1p(out_degree),
        in_degree,
        np.log1p(in_degree),
    ]).astype(np.float32)

    return np.hstack([structural, neighbor_mean])


def build_models(y_train):
    positive = np.sum(y_train == 1)
    negative = np.sum(y_train == 0)

    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42,
            )),
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),

        "XGBoost": XGBClassifier(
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
        ),
    }


def main():
    print("Loading YelpChi dataset...")
    X, y, relations = load_yelpchi()

    print("Extracting individual relation features...")

    relation_features = {
        name: extract_relation_features(X, matrix)
        for name, matrix in relations.items()
    }

    feature_sets = {
        "Original": X,
        "RUR-only": relation_features["net_rur"],
        "RTR-only": relation_features["net_rtr"],
        "RSR-only": relation_features["net_rsr"],
        "Original + RUR": np.hstack([
            X, relation_features["net_rur"]
        ]),
        "Original + RTR": np.hstack([
            X, relation_features["net_rtr"]
        ]),
        "Original + RSR": np.hstack([
            X, relation_features["net_rsr"]
        ]),
    }

    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    y_train = y[train_idx]
    y_test = y[test_idx]

    results = []

    for feature_name, features in feature_sets.items():
        print(f"\n========== {feature_name} ==========")
        print("Feature count:", features.shape[1])

        X_train = features[train_idx]
        X_test = features[test_idx]

        for model_name, model in build_models(y_train).items():
            print(f"Training {model_name}...")

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test)[:, 1]

            metrics = {
                "Feature_Set": feature_name,
                "Model": model_name,
                "Feature_Count": features.shape[1],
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
                f"F1: {metrics['F1']:.4f} | "
                f"ROC-AUC: {metrics['ROC_AUC']:.4f} | "
                f"PR-AUC: {metrics['PR_AUC']:.4f}"
            )

    results_df = pd.DataFrame(results).sort_values(
        "PR_AUC", ascending=False
    )

    results_df.to_csv(
        "reports/relation_ablation_results.csv",
        index=False,
    )

    print("\n========== FINAL RESULTS ==========")
    print(results_df.to_string(index=False))
    print("\nSaved: reports/relation_ablation_results.csv")


if __name__ == "__main__":
    main()
