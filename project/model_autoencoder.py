# =========================
# model_autoencoder.py
# =========================

from sklearn.neural_network import MLPRegressor
import numpy as np


class AEModel:

    def __init__(self, input_dim):

        self.model = MLPRegressor(
            hidden_layer_sizes=(16, 8, 16),
            max_iter=200,
            random_state=42
        )

        self.threshold = None

    def train(self, X):

        self.model.fit(X, X)

        pred = self.model.predict(X)

        loss = np.mean(
            (X - pred) ** 2,
            axis=1
        )

        self.threshold = (
            np.mean(loss)
            + 2 * np.std(loss)
        )

    def predict(self, X):

        pred = self.model.predict(X)

        loss = np.mean(
            (X - pred) ** 2,
            axis=1
        )

        return [
            1 if l > self.threshold else 0
            for l in loss
        ]