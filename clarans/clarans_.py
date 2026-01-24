from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    ClusterMixin,
    TransformerMixin
)


class CLARANS(
    BaseEstimator, ClassNamePrefixFeaturesOutMixin, TransformerMixin, ClusterMixin
):
    """
    Docstring for CLARANS
    """

    def __init__(self):
        super().__init__()

    def fit(self, X, y=None, **kwargs):
        pass

    def fit_transform(self, X, y=None, **kwargs):
        pass

    def transform(self, X):
        pass

    def fit_predict(self, X, y=None):
        pass

    def predict(self, X):
        pass

    def score(self, X, y):
        pass
