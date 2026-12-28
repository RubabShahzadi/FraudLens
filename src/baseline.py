import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier

from src.data_loader import load_yelpchi


def run_baselines():
    X, y, _ = load_yelpchi()

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Training records:", len(y_train))
    print("Testing records:", len(y_test))
    print("Training class distribution:", np.unique(
        y_train, return_counts=True
    ))

    # Handle class imbalance using training labels only
    negative_count = np.sum(y_train == 0)
    positive_count = np.sum(y_train == 1)
    scale_pos_weight = negative_count / positive_count

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1
        )
    }

    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "Model": name,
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
            )
        }

        results.append(metrics)

        print("\nMetrics:")
        for metric, value in metrics.items():
            if metric != "Model":
                print(f"{metric}: {value:.4f}")

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        print("\nClassification Report:")
        print(classification_report(
            y_test, predictions, zero_division=0
        ))

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="PR_AUC", ascending=False
    )

    results_df.to_csv(
        "reports/baseline_results.csv",
        index=False
    )

    print("\n========== BASELINE COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))
    print("\nResults saved to reports/baseline_results.csv")


if __name__ == "__main__":
    run_baselines()
