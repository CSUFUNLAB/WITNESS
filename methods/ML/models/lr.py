import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

class LRModel:
    def __init__(self):
        self.model = None
        self.is_multilabel = False

    def fit(self, X, y):
        self.is_multilabel = np.ndim(y) == 2 and y.shape[1] > 1

        if self.is_multilabel:
            base = LogisticRegression(
                solver="liblinear",
                class_weight="balanced",
                max_iter=1000
            )
            self.model = OneVsRestClassifier(base)
        else:
            self.model = LogisticRegression(
                solver="liblinear",
                class_weight="balanced",
                max_iter=1000
            )

        self.model.fit(X, y)

    def predict(self, X):
        if self.is_multilabel:
            probs = self.model.predict_proba(X)
            return (probs >= 0.25).astype(int)

        return self.model.predict(X)
