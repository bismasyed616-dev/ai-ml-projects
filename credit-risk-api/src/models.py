"""Model classes (kept in their own module so joblib can unpickle them from the API)."""
import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SEED = 42


class LogisticModel:
    """L2-regularised logistic regression (baseline), fitted with L-BFGS on standardised features."""

    def __init__(self, l2=1.0):
        self.l2 = l2

    def fit(self, X, y):
        A = X.to_numpy(float)
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-9
        A = np.c_[np.ones(len(A)), (A - self.mu) / self.sd]
        y = np.asarray(y, float)

        def loss(w):
            z = A @ w
            ll = np.logaddexp(0, z) - y * z
            return ll.mean() + 0.5 * self.l2 * (w[1:] ** 2).sum() / len(y), \
                A.T @ (expit(z) - y) / len(y) + np.r_[0, self.l2 * w[1:]] / len(y)

        self.w = minimize(loss, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def predict(self, X):
        A = (X.to_numpy(float) - self.mu) / self.sd
        return expit(np.c_[np.ones(len(A)), A] @ self.w)


class GBMModel:
    """LightGBM booster with early stopping on a held-out validation set."""

    def __init__(self, params=None):
        self.params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 80,
                       "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
                       "verbose": -1, "seed": SEED, **(params or {})}

    def fit(self, X, y, X_val=None, y_val=None, rounds=None):
        dtr = lgb.Dataset(X, label=y)
        if rounds is None:
            dv = lgb.Dataset(X_val, label=y_val)
            self.booster = lgb.train(self.params, dtr, 2000, valid_sets=[dv],
                                     callbacks=[lgb.early_stopping(50, verbose=False)])
            self.best_rounds = self.booster.best_iteration
        else:
            self.booster = lgb.train(self.params, dtr, rounds)
            self.best_rounds = rounds
        return self

    def predict(self, X):
        return self.booster.predict(X)
