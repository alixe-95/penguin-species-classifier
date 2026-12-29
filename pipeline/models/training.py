from .baseline import fit_baseline
from .centroid import fit_nearest_centroid
from .knn import fit_knn


def fit_models(train):
    return {
        "baseline": fit_baseline(train),
        "centroid": fit_nearest_centroid(train),
        "knn": fit_knn(train),
    }
