# =========================
# model_iforest.py
# =========================

from sklearn.ensemble import IsolationForest


class IForestModel:

    def __init__(self):

        self.model = IsolationForest(
            contamination=0.05,
            random_state=42
        )

    def train(self, X):

        self.model.fit(X)

    def predict(self, X):

        preds = self.model.predict(X)

        return [
            1 if p == -1 else 0
            for p in preds
        ]