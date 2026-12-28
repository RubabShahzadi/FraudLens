import numpy as np
import scipy.sparse as sp

from src.data_loader import load_yelpchi


def extract_graph_features(X, relations):
    """
    Extract structural and neighborhood features from
    the three YelpChi relation networks.

    No labels are used during feature extraction.
    """

    graph_feature_blocks = []

    for name, matrix in relations.items():

        # Convert to CSR and treat nonzero entries as edges
        adjacency = matrix.tocsr(copy=True)
        adjacency.data[:] = 1.0

        # Remove self-loops
        adjacency.setdiag(0)
        adjacency.eliminate_zeros()

        # Row and column degrees
        out_degree = np.asarray(
            adjacency.sum(axis=1)
        ).ravel()

        in_degree = np.asarray(
            adjacency.sum(axis=0)
        ).ravel()

        # Mean features of row-connected neighbors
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

        # Structural features
        structural = np.column_stack([
            out_degree,
            np.log1p(out_degree),
            in_degree,
            np.log1p(in_degree)
        ]).astype(np.float32)

        # Combine structural and neighborhood features
        relation_features = np.hstack([
            structural,
            neighbor_mean
        ])

        graph_feature_blocks.append(relation_features)

        print(f"\nRelation: {name}")
        print("Outgoing degree mean:", round(out_degree.mean(), 3))
        print("Incoming degree mean:", round(in_degree.mean(), 3))
        print("Isolated outgoing nodes:", int(
            np.sum(out_degree == 0)
        ))
        print("Generated features:", relation_features.shape[1])

    graph_features = np.hstack(graph_feature_blocks)

    print("\n========== GRAPH FEATURE SUMMARY ==========")
    print("Original features:", X.shape)
    print("Graph-derived features:", graph_features.shape)
    print("Combined features:", (
        X.shape[0],
        X.shape[1] + graph_features.shape[1]
    ))

    return graph_features


if __name__ == "__main__":
    X, y, relations = load_yelpchi()

    graph_features = extract_graph_features(
        X,
        relations
    )

    combined = np.hstack([X, graph_features])

    print("\nFinal combined matrix:", combined.shape)
    print("Missing values:", np.isnan(combined).sum())
    print("Infinite values:", np.isinf(combined).sum())
