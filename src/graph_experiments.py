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
    confusion_matrix,
)

from xgboost import XGBClassifier

from src.data_loader import load_yelpchi
from src.graph_features import extract_graph_features


def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions
    ).ravel()

    return {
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
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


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

    print("Extracting graph features...")

    G = extract_graph_features(X, relations)

    feature_sets = {
        "Original": X,
        "Graph-only": G,
        "Combined": np.hstack([X, G]),
    }

    X_train_idx, X_test_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    y_train = y[X_train_idx]
    y_test = y[X_test_idx]

    results = []

    print("\n========== EXPERIMENTS ==========")

    for feature_name, features in feature_sets.items():

        print(f"\nFeature set: {feature_name}")
        print("Feature count:", features.shape[1])

        X_train = features[X_train_idx]
        X_test = features[X_test_idx]

        models = build_models(y_train)

        for model_name, model in models.items():

            print(f"Training {model_name}...")

            metrics = evaluate_model(
                model,
                X_train,
                X_test,
                y_train,
                y_test,
            )

            results.append({
                "Feature_Set": feature_name,
                "Model": model_name,
                "Feature_Count": features.shape[1],
                **metrics,
            })

            print(
                f"F1: {metrics['F1']:.4f} | "
                f"ROC-AUC: {metrics['ROC_AUC']:.4f} | "
                f"PR-AUC: {metrics['PR_AUC']:.4f}"
            )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="PR_AUC",
        ascending=False,
    )

    results_df.to_csv(
        "reports/graph_experiment_results.csv",
        index=False,
    )

    print("\n========== FINAL RESULTS ==========")
    print(
        results_df[
            [
                "Feature_Set",
                "Model",
                "Feature_Count",
                "Precision",
                "Recall",
                "F1",
                "ROC_AUC",
                "PR_AUC",
            ]
        ].to_string(index=False)
    )

    print(
        "\nResults saved to "
        "reports/graph_experiment_results.csv"
    )


if __name__ == "__main__":
    main()