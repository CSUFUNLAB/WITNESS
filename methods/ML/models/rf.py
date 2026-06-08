from sklearn.ensemble import RandomForestClassifier

class RFModel:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=60,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)
