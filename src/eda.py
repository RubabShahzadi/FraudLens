import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data_loader import load_yelpchi


def run_eda():
    X, y, relations = load_yelpchi()

    print("\n========== FRAUDLENS: DATASET EDA ==========")

    # 1. Dataset overview
    print("\n1. DATASET OVERVIEW")
    print("Records:", X.shape[0])
    print("Features:", X.shape[1])
    print("Missing values:", np.isnan(X).sum())
    print("Infinite values:", np.isinf(X).sum())

    # 2. Class distribution
    print("\n2. CLASS DISTRIBUTION")
    counts = pd.Series(y).value_counts().sort_index()

    for label, count in counts.items():
        print(
            f"Label {label}: {count} "
            f"({count / len(y) * 100:.2f}%)"
        )

    # 3. Feature statistics
    print("\n3. FEATURE STATISTICS")
    feature_df = pd.DataFrame(X, columns=[
        f"feature_{i}" for i in range(X.shape[1])
    ])

    print(feature_df.describe().round(3).to_string())

    print("\nConstant features:",
          int((feature_df.nunique() <= 1).sum()))

    feature_df.describe().T.to_csv(
        "reports/feature_statistics.csv"
    )

    # 4. Graph statistics
    print("\n4. GRAPH RELATIONSHIP STATISTICS")

    for name, matrix in relations.items():
        matrix = matrix.tocsr()
        degrees = np.asarray(matrix.sum(axis=1)).ravel()

        print(f"\n{name}")
        print("Nodes:", matrix.shape[0])
        print("Non-zero entries:", matrix.nnz)
        print("Average degree:", round(degrees.mean(), 3))
        print("Median degree:", round(float(np.median(degrees)), 3))
        print("Isolated nodes:", int(np.sum(degrees == 0)))

    print("\nEDA complete. Feature statistics saved.")


if __name__ == "__main__":
    run_eda()
