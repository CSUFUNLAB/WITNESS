import numpy as np
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier

class SVMModel:
    def __init__(self):
        self.model = None
        self.is_multilabel = False

    def fit(self, X, y):
        self.is_multilabel = np.ndim(y) == 2 and y.shape[1] > 1

        base_svc = SVC(
            kernel="rbf",
            C=1.0,
            gamma="auto",
            probability=True,
            class_weight="balanced"
        )

        if self.is_multilabel:
            self.model = OneVsRestClassifier(base_svc, n_jobs=-1)
        else:
            self.model = base_svc

        self.model.fit(X, y)

    def predict(self, X):
        if self.is_multilabel:
            probs = self.model.predict_proba(X)
            return (probs >= 0.3).astype(int)

        return self.model.predict(X)
