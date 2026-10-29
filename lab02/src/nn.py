"""Two-hidden-layer MLP implemented from scratch with NumPy.

Architecture: 64 -> W -> ReLU -> W -> ReLU -> 10 -> softmax.
Weights (64,W), (W,W), (W,10); biases (W,), (W,), (10,); weights ~ N(0, 0.01).

Gradients (B = batch size, Y one-hot, P = softmax output):
    dZ3 = (P - Y) / B                       softmax + mean cross-entropy
    dW3 = A2^T dZ3      db3 = sum_rows(dZ3)
    dA2 = dZ3 W3^T      dZ2 = dA2 * [Z2 > 0]  ReLU derivative
    dW2 = A1^T dZ2      db2 = sum_rows(dZ2)
    dA1 = dZ2 W2^T      dZ1 = dA1 * [Z1 > 0]
    dW1 = X^T dZ1       db1 = sum_rows(dZ1)
"""
import numpy as np

PARAM_NAMES = ("W1", "b1", "W2", "b2", "W3", "b3")


def init_params(width, n_in=64, n_out=10, std=0.01, rng=None, dtype=np.float64):
    rng = rng if rng is not None else np.random.default_rng(42)
    return {
        "W1": rng.normal(0.0, std, (n_in, width)).astype(dtype),
        "b1": np.zeros(width, dtype=dtype),
        "W2": rng.normal(0.0, std, (width, width)).astype(dtype),
        "b2": np.zeros(width, dtype=dtype),
        "W3": rng.normal(0.0, std, (width, n_out)).astype(dtype),
        "b3": np.zeros(n_out, dtype=dtype),
    }


def relu(z):
    return np.maximum(z, 0.0)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(params, X):
    """Layer-by-layer forward pass. Returns probabilities and a cache for backward."""
    Z1 = X @ params["W1"] + params["b1"]
    A1 = relu(Z1)
    Z2 = A1 @ params["W2"] + params["b2"]
    A2 = relu(Z2)
    Z3 = A2 @ params["W3"] + params["b3"]
    P = softmax(Z3)
    cache = {"X": X, "Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2, "Z3": Z3, "P": P}
    return P, cache


def cross_entropy(P, Y, eps=1e-12):
    """Mean cross-entropy between predicted probabilities P and one-hot labels Y."""
    return float(-np.sum(Y * np.log(P + eps)) / P.shape[0])


def loss_from_logits(Z3, Y):
    """Same loss computed with log-sum-exp (more precise, used for gradient checking)."""
    m = Z3.max(axis=1, keepdims=True)
    log_p = Z3 - m - np.log(np.exp(Z3 - m).sum(axis=1, keepdims=True))
    return float(-np.sum(Y * log_p) / Z3.shape[0])


def loss_difference(Z_plus, Z_minus, Y):
    """L(Z_plus) - L(Z_minus) for mean cross-entropy, computed without cancellation.

    Subtracting two losses of ~2.3 loses about 16 - 11 = 5 significant digits
    when the difference is ~1e-11, which swamps gradients of size ~1e-6.
    Instead work with d = Z_plus - Z_minus (tiny, exact to ~1e-16 relative):
        log p_y(+) - log p_y(-) = d_y - log( sum_k e_k exp(d_k) / sum_k e_k ),
    with e_k = exp(Z_minus_k - max) and log1p/expm1 for the near-zero terms.
    """
    d = Z_plus - Z_minus
    e = np.exp(Z_minus - Z_minus.max(axis=1, keepdims=True))
    d_lse = np.log1p((e * np.expm1(d)).sum(axis=1) / e.sum(axis=1))
    d_log_py = (Y * d).sum(axis=1) - d_lse
    return float(-d_log_py.sum() / Z_plus.shape[0])


def backward(params, cache, Y):
    B = Y.shape[0]
    dZ3 = (cache["P"] - Y) / B
    grads = {"W3": cache["A2"].T @ dZ3, "b3": dZ3.sum(axis=0)}
    dZ2 = (dZ3 @ params["W3"].T) * (cache["Z2"] > 0)
    grads["W2"] = cache["A1"].T @ dZ2
    grads["b2"] = dZ2.sum(axis=0)
    dZ1 = (dZ2 @ params["W2"].T) * (cache["Z1"] > 0)
    grads["W1"] = cache["X"].T @ dZ1
    grads["b1"] = dZ1.sum(axis=0)
    return grads


def sgd_step(params, grads, lr):
    for k in PARAM_NAMES:
        params[k] -= lr * grads[k]


def predict(params, X):
    return forward(params, X)[0].argmax(axis=1)
