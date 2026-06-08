from sklearn.neighbors import KNeighborsClassifier

class KNNModel:
    def __init__(self):
        self.model = KNeighborsClassifier(n_neighbors=3, weights="distance")

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)
