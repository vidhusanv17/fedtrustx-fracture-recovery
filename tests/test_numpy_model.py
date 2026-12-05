import numpy as np

from fedtrustx.numpy_model import FusionConfig, FusionNet, sgd_train


def batch(n=24, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 6)), rng.random((n, 5)), rng.random((n, 4)), rng.integers(0, 2, n).astype(float)


def small_net():
    return FusionNet(FusionConfig(embedding_dim=6, clinical_dim=5, proj_dim=7, clinical_hidden=5, trunk=(9, 6),
                                  lambda_cls=0.7, lambda_reg=(1.0, 0.5, 2.0, 1.5), huber_delta=0.2))


def test_gradient_matches_finite_differences():
    net = small_net()
    emb, clin, y, r = batch()
    theta = net.init(seed=3) + 0.05 * np.random.default_rng(4).normal(size=net.num_params)
    _, grad = net.loss_and_grad(theta, emb, clin, y, r)
    step = 1e-6
    for i in np.random.default_rng(5).choice(net.num_params, 60, replace=False):
        up, down = theta.copy(), theta.copy()
        up[i] += step
        down[i] -= step
        numeric = (net.loss_and_grad(up, emb, clin, y, r)[0] - net.loss_and_grad(down, emb, clin, y, r)[0]) / (2 * step)
        assert abs(numeric - grad[i]) < 1e-6 + 1e-4 * abs(numeric), i


def test_parameter_groups_cover_the_vector_once():
    net = small_net()
    masks = [net.mask([g]) for g in ("encoders", "trunk", "heads")]
    assert sum(m.sum() for m in masks) == net.num_params
    assert not (masks[0] & masks[1]).any() and not (masks[1] & masks[2]).any()
    assert net.mask(["trunk", "heads"]).sum() == masks[1].sum() + masks[2].sum()


def test_training_lowers_the_loss_and_prox_term_holds_the_model_back():
    net = small_net()
    emb, clin, y, r = batch(n=200, seed=1)
    start = net.init(seed=0)
    kwargs = dict(epochs=20, batch_size=32, lr=0.05, momentum=0.9)
    free = sgd_train(net, start, emb, clin, y, r, rng=np.random.default_rng(0), **kwargs)
    assert net.loss_and_grad(free, emb, clin, y, r)[0] < 0.8 * net.loss_and_grad(start, emb, clin, y, r)[0]
    held = sgd_train(net, start, emb, clin, y, r, rng=np.random.default_rng(0), prox_mu=5.0, anchor=start, **kwargs)
    assert np.linalg.norm(held - start) < np.linalg.norm(free - start)
    reg, prob = net.predict(free, emb, clin)
    assert reg.shape == (200, 4) and prob.shape == (200,) and prob.min() >= 0 and prob.max() <= 1
