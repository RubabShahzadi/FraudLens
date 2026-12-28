import scipy.io
import numpy as np
import scipy.sparse as sp


def load_yelpchi(path="data/raw/YelpChi.mat"):
    data = scipy.io.loadmat(path)

    features = data["features"]
    if sp.issparse(features):
        features = features.toarray()

    features = np.asarray(features, dtype=np.float32)

    labels = np.asarray(data["label"]).reshape(-1).astype(np.int64)

    relations = {
        name: data[name].tocsr()
        for name in ["net_rur", "net_rtr", "net_rsr"]
    }

    return features, labels, relations


if __name__ == "__main__":
    X, y, relations = load_yelpchi()

    print("Features:", X.shape)
    print("Labels:", y.shape)
    print("Class distribution:", np.unique(y, return_counts=True))

    for name, matrix in relations.items():
        print(f"{name}: shape={matrix.shape}, edges={matrix.nnz}")
