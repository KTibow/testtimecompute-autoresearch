"""The deliverable: our event calibrator (see README.md for the contract).

Calibrator().fit(data) is called once with
    data = {"train": {...}, "deploy_unlabeled": {...}}      (the arrays of data/train.npz, data/deploy_unlabeled.npz)
then predict_batch(scores, meta, batch_id) once per deployment batch (all rows of that batch at once); it must return
P(malicious) for every row, as an array of shape (n,).

Right now this is a copy of baseline_calibrate.py (Platt scaling of s0 only).
"""

import numpy as np


class Calibrator:
    def fit(self, data):
        s0 = data["train"]["scores"][:, 0]
        y = data["train"]["y"].astype(float)
        self.mu, self.sd = s0.mean(), s0.std()
        x = (s0 - self.mu) / self.sd
        X = np.stack([x, np.ones_like(x)], axis=1)
        w = np.zeros(2)
        for _ in range(50):                       # Newton's method for logistic regression
            p = 1.0 / (1.0 + np.exp(-(X @ w)))
            H = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2)
            w -= np.linalg.solve(H, X.T @ (p - y))
        self.w = w
        return self

    def predict_batch(self, scores, meta, batch_id):
        x = (scores[:, 0] - self.mu) / self.sd
        return 1.0 / (1.0 + np.exp(-(self.w[0] * x + self.w[1])))
