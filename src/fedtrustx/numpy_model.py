"""The prediction model on top of the image embedding, in plain NumPy.

Same layout as the paper: a projection of the image embedding, a two-layer
clinical encoder, a fusion trunk, four regression heads (BHS, MRS, MRI,
duration) and one delayed-recovery head. Writing it in NumPy keeps the
simulator light enough to run anywhere; the PyTorch model with the DenseNet121
image branch is in torch_model.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FusionConfig:
    embedding_dim: int
    clinical_dim: int
    proj_dim: int = 32
    clinical_hidden: int = 32
    trunk: tuple = (64, 32)
    lambda_cls: float = 1.0
    lambda_reg: tuple = (1.0, 1.0, 1.0, 1.0)
    huber_delta: float = 0.1


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class FusionNet:
    """Stateless network: the parameters live in one flat vector passed to each call."""

    GROUPS = {"encoders": ("proj", "clin"), "trunk": ("trunk",), "heads": ("reg", "cls")}

    def __init__(self, config: FusionConfig):
        c = self.config = config
        t1, t2 = c.trunk
        h = c.clinical_hidden
        self.shapes = [
            ("proj_w", (c.embedding_dim, c.proj_dim)), ("proj_b", (c.proj_dim,)),
            ("clin1_w", (c.clinical_dim, h)), ("clin1_b", (h,)),
            ("clin2_w", (h, h)), ("clin2_b", (h,)),
            ("trunk1_w", (c.proj_dim + h, t1)), ("trunk1_b", (t1,)),
            ("trunk2_w", (t1, t2)), ("trunk2_b", (t2,)),
            ("reg_w", (t2, 4)), ("reg_b", (4,)),
            ("cls_w", (t2, 1)), ("cls_b", (1,)),
        ]
        self.slices, start = {}, 0
        for name, shape in self.shapes:
            size = int(np.prod(shape))
            self.slices[name] = slice(start, start + size)
            start += size
        self.num_params = start

    def init(self, seed=0):
        """He initialisation for the weights, zeros for the biases."""
        rng = np.random.default_rng(seed)
        theta = np.zeros(self.num_params)
        for name, shape in self.shapes:
            if name.endswith("_w"):
                theta[self.slices[name]] = rng.normal(0.0, np.sqrt(2.0 / shape[0]), int(np.prod(shape)))
        return theta

    def mask(self, groups):
        """Boolean mask over the flat vector for parameter groups: encoders, trunk, heads."""
        prefixes = tuple(p for g in groups for p in self.GROUPS[g])
        m = np.zeros(self.num_params, dtype=bool)
        for name, _ in self.shapes:
            if name.startswith(prefixes):
                m[self.slices[name]] = True
        return m

    def _unpack(self, theta):
        return {name: theta[self.slices[name]].reshape(shape) for name, shape in self.shapes}

    def _forward(self, p, emb, clin):
        a_img = emb @ p["proj_w"] + p["proj_b"]
        a_c1 = clin @ p["clin1_w"] + p["clin1_b"]
        h_c1 = np.maximum(a_c1, 0.0)
        a_c2 = h_c1 @ p["clin2_w"] + p["clin2_b"]
        z = np.concatenate([np.maximum(a_img, 0.0), np.maximum(a_c2, 0.0)], axis=1)
        a_t1 = z @ p["trunk1_w"] + p["trunk1_b"]
        h_t1 = np.maximum(a_t1, 0.0)
        a_t2 = h_t1 @ p["trunk2_w"] + p["trunk2_b"]
        h_t2 = np.maximum(a_t2, 0.0)
        reg = h_t2 @ p["reg_w"] + p["reg_b"]
        logit = (h_t2 @ p["cls_w"] + p["cls_b"])[:, 0]
        return reg, logit, (a_img, a_c1, h_c1, a_c2, z, a_t1, h_t1, a_t2, h_t2)

    def predict(self, theta, emb, clin):
        """Regression outputs on the 0-1 scale and the delayed-recovery probability."""
        reg, logit, _ = self._forward(self._unpack(theta), emb, clin)
        return reg, _sigmoid(logit)

    def loss_and_grad(self, theta, emb, clin, y, r):
        """Mean multi-task loss (binary cross-entropy + Huber) and its gradient."""
        c = self.config
        p = self._unpack(theta)
        reg, logit, (a_img, a_c1, h_c1, a_c2, z, a_t1, h_t1, a_t2, h_t2) = self._forward(p, emb, clin)
        n = len(r)
        lam = np.asarray(c.lambda_reg, dtype=np.float64)
        err = reg - y
        absolute = np.abs(err)
        huber = np.where(absolute <= c.huber_delta, 0.5 * err ** 2,
                         c.huber_delta * (absolute - 0.5 * c.huber_delta))
        bce = np.logaddexp(0.0, logit) - r * logit
        loss = (c.lambda_cls * bce.sum() + (huber * lam).sum()) / n

        d_logit = c.lambda_cls * (_sigmoid(logit) - r) / n
        d_reg = lam * np.clip(err, -c.huber_delta, c.huber_delta) / n
        g = np.empty_like(theta)

        def put(name, value):
            g[self.slices[name]] = value.ravel()

        put("cls_w", h_t2.T @ d_logit[:, None])
        put("cls_b", d_logit.sum(keepdims=True))
        put("reg_w", h_t2.T @ d_reg)
        put("reg_b", d_reg.sum(axis=0))
        d_t2 = (d_reg @ p["reg_w"].T + d_logit[:, None] @ p["cls_w"].T) * (a_t2 > 0)
        put("trunk2_w", h_t1.T @ d_t2)
        put("trunk2_b", d_t2.sum(axis=0))
        d_t1 = (d_t2 @ p["trunk2_w"].T) * (a_t1 > 0)
        put("trunk1_w", z.T @ d_t1)
        put("trunk1_b", d_t1.sum(axis=0))
        d_z = d_t1 @ p["trunk1_w"].T
        d_img = d_z[:, :c.proj_dim] * (a_img > 0)
        put("proj_w", emb.T @ d_img)
        put("proj_b", d_img.sum(axis=0))
        d_c2 = d_z[:, c.proj_dim:] * (a_c2 > 0)
        put("clin2_w", h_c1.T @ d_c2)
        put("clin2_b", d_c2.sum(axis=0))
        d_c1 = (d_c2 @ p["clin2_w"].T) * (a_c1 > 0)
        put("clin1_w", clin.T @ d_c1)
        put("clin1_b", d_c1.sum(axis=0))
        return float(loss), g


def sgd_train(net, theta, emb, clin, y, r, *, epochs, batch_size, lr, momentum, rng,
              prox_mu=0.0, anchor=None):
    """Mini-batch SGD with momentum. prox_mu > 0 adds the FedProx term mu/2 * |theta - anchor|^2."""
    theta = theta.copy()
    velocity = np.zeros_like(theta)
    n = len(r)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            _, grad = net.loss_and_grad(theta, emb[idx], clin[idx], y[idx], r[idx])
            if prox_mu:
                grad = grad + prox_mu * (theta - anchor)
            velocity = momentum * velocity + grad
            theta -= lr * velocity
    return theta
