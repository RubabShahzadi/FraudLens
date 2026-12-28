import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from src.data_loader import load_yelpchi
from src.leakage_aware_experiment import (
    extract_train_neighbor_features,
    build_xgboost,
)

SEEDS = [21, 42, 63, 84, 105]
THRESHOLD = 0.5


def main():
    print("Loading YelpChi...")
    X, y, relations = load_yelpchi()

    Path("reports").mkdir(exist_ok=True)

    all_predictions = []
    seed_summaries = []
    confusion_results = []

    for seed in SEEDS:
        print(f"\n========== ERROR ANALYSIS: SEED {seed} ==========")

        train_idx, test_idx = train_test_split(
            np.arange(len(y)),
            test_size=0.20,
            random_state=seed,
            stratify=y,
        )

        y_train = y[train_idx]
        y_test = y[test_idx]

        print("Extracting train-neighbor-only graph features...")

        G = extract_train_neighbor_features(
            X,
            relations,
            train_idx,
        )

        combined_features = np.hstack([X, G])

        print("Training Combined XGBoost...")

        model = build_xgboost(y_train, seed)

        model.fit(
            combined_features[train_idx],
            y_train,
        )

        probabilities = model.predict_proba(
            combined_features[test_idx]
        )[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        ).ravel()

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        error_types = np.select(
            [
                (y_test == 1) & (predictions == 1),
                (y_test == 0) & (predictions == 0),
                (y_test == 0) & (predictions == 1),
                (y_test == 1) & (predictions == 0),
            ],
            ["TP", "TN", "FP", "FN"],
            default="Unknown",
        )

        seed_predictions = pd.DataFrame({
            "Seed": seed,
            "Node_Index": test_idx,
            "Actual_Label": y_test,
            "Predicted_Label": predictions,
            "Suspicious_Probability": probabilities,
            "Threshold": THRESHOLD,
            "Prediction_Type": error_types,
        })

        all_predictions.append(seed_predictions)

        seed_summaries.append({
            "Seed": seed,
            "True_Negatives": tn,
            "False_Positives": fp,
            "False_Negatives": fn,
            "True_Positives": tp,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Total_Errors": fp + fn,
        })

        confusion_results.append({
            "Seed": seed,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        })

        print(f"TN: {tn} | FP: {fp}")
        print(f"FN: {fn} | TP: {tp}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1: {f1:.4f}")

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    summary_df = pd.DataFrame(seed_summaries)
    confusion_df = pd.DataFrame(confusion_results)

    predictions_df.to_csv(
        "reports/error_analysis_predictions.csv",
        index=False,
    )

    summary_df.to_csv(
        "reports/error_analysis_summary.csv",
        index=False,
    )

    confusion_df.to_csv(
        "reports/error_analysis_confusion_matrices.csv",
        index=False,
    )

    metric_columns = [
        "Precision",
        "Recall",
        "F1",
        "False_Positives",
        "False_Negatives",
        "Total_Errors",
    ]

    summary_stats = summary_df.copy()
    summary_stats["False_Positives"] = summary_stats["False_Positives"] if "False_Positives" in summary_stats else summary_stats["False_Positives"] if False else summary_stats["False_Positives"]

    print("\n========== ERROR ANALYSIS SUMMARY ==========")
    print(summary_df.round(4).to_string(index=False))

    print("\nPrediction type counts across all evaluated splits:")
    print(
        predictions_df["Prediction_Type"]
        .value_counts()
        .to_string()
    )

    print("\nSaved:")
    print("reports/error_analysis_predictions.csv")
    print("reports/error_analysis_summary.csv")
    print("reports/error_analysis_confusion_matrices.csv")


if __name__ == "__main__":
    main()
