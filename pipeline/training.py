from classifiers.baseline import fit_baseline
from classifiers.centroid import fit_nearest_centroid
from classifiers.knn import fit_knn


def fit_models(train):
    return {
        "baseline": fit_baseline(train),
        "centroid": fit_nearest_centroid(train),
        "knn": fit_knn(train),
    }
