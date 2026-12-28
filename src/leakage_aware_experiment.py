import numpy as np
import pandas as pd
import scipy.sparse as sp

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from xgboost import XGBClassifier

from src.data_loader import load_yelpchi


SEEDS = [21, 42, 63, 84, 105]


def extract_train_neighbor_features(X, relations, train_idx):
    """
    Build graph features using training nodes only as neighbors.

    Test-node features and relationships cannot contribute
    to training-node feature aggregation.
    """

    n = X.shape[0]
    graph_blocks = []

    for name, matrix in relations.items():
        adjacency = matrix.tocsr(copy=True)
        adjacency.data[:] = 1.0
        adjacency.setdiag(0)
        adjacency.eliminate_zeros()

        # Only training nodes can act as neighbors.
        train_neighbors = adjacency[:, train_idx]

        out_degree = np.asarray(
            train_neighbors.sum(axis=1)
        ).ravel()

        # Incoming edges originating only from training nodes.
        incoming = adjacency[train_idx, :]
        in_degree = np.asarray(
            incoming.sum(axis=0)
        ).ravel()

        neighbor_sum = train_neighbors @ X[train_idx]

        neighbor_mean = np.zeros(
            (n, X.shape[1]),
            dtype=np.float32,
        )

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

        relation_features = np.hstack([
            structural,
            neighbor_mean,
        ])

        graph_blocks.append(relation_features)

        print(
            f"{name}: training-neighbor features "
            f"generated ({relation_features.shape[1]})"
        )

    return np.hstack(graph_blocks)


def build_xgboost(y_train, seed):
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

    results = []

    for seed in SEEDS:
        print(f"\n========== SEED {seed} ==========")

        train_idx, test_idx = train_test_split(
            np.arange(len(y)),
            test_size=0.20,
            random_state=seed,
            stratify=y,
        )

        y_train = y[train_idx]
        y_test = y[test_idx]

        print("Building training-neighbor graph features...")

        G = extract_train_neighbor_features(
            X,
            relations,
            train_idx,
        )

        rur = extract_train_neighbor_features(
            X,
            {"net_rur": relations["net_rur"]},
            train_idx,
        )

        rsr = extract_train_neighbor_features(
            X,
            {"net_rsr": relations["net_rsr"]},
            train_idx,
        )

        feature_sets = {
            "Original": X,
            "Original + RUR": np.hstack([X, rur]),
            "Original + RSR": np.hstack([X, rsr]),
            "Combined": np.hstack([X, G]),
        }

        for feature_name, features in feature_sets.items():
            print(f"\nTraining {feature_name}...")

            model = build_xgboost(y_train, seed)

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
                f"F1={metrics['F1']:.4f} | "
                f"ROC-AUC={metrics['ROC_AUC']:.4f} | "
                f"PR-AUC={metrics['PR_AUC']:.4f}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "reports/leakage_aware_seed_results.csv",
        index=False,
    )

    summary = (
        results_df.groupby("Feature_Set")[
            ["Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
        ]
        .agg(["mean", "std"])
    )

    summary.to_csv(
        "reports/leakage_aware_summary.csv"
    )

    print("\n========== LEAKAGE-AWARE SUMMARY ==========")
    print(summary.round(4).to_string())

    print("\nSaved:")
    print("reports/leakage_aware_seed_results.csv")
    print("reports/leakage_aware_summary.csv")


if __name__ == "__main__":
    main()
