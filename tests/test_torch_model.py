import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from fedtrustx import build_rule  # noqa: E402
from fedtrustx.data import synthetic_radiographs  # noqa: E402
from fedtrustx.torch_model import (MultimodalRecoveryNet, get_shared, grad_cam, image_embeddings,  # noqa: E402
                                   local_state, local_update, multitask_loss, predict, run_federated,
                                   set_shared, shared_parameter_names)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return MultimodalRecoveryNet(clinical_dim=12)


def loader(n=8, seed=0, size=64):
    rng = np.random.default_rng(seed)
    severity = rng.integers(0, 3, n)
    data = TensorDataset(torch.from_numpy(synthetic_radiographs(severity, size=size, seed=seed)),
                         torch.from_numpy(rng.random((n, 12)).astype(np.float32)),
                         torch.from_numpy(rng.random((n, 4)).astype(np.float32)),
                         torch.from_numpy((severity > 0).astype(np.float32)))
    return DataLoader(data, batch_size=4, shuffle=False)


def test_parameter_split_matches_the_numbers_in_the_paper(model):
    names = shared_parameter_names(model)
    params = dict(model.named_parameters())
    assert sum(params[n].numel() for n in names if n.startswith("features.")) == 2_129_920     # block-4 convolutions
    assert sum(params[n].numel() for n in names) == 2_513_029                                   # everything sent
    on_site = [n for n, p in params.items() if p.requires_grad and n not in names]
    assert sum(params[n].numel() for n in on_site) == 28_160 + 2_048                            # block-4 and final batch norm
    assert all("norm" in n for n in on_site)
    assert sum(p.numel() for p in model.features.parameters()) == 6_953_856
    frozen = [n for n, p in params.items() if not p.requires_grad]
    assert frozen and all(n.startswith("features.") and "denseblock4" not in n and "norm5" not in n for n in frozen)


def test_shared_vector_round_trip(model):
    v = get_shared(model)
    assert v.dtype == np.float32 and v.shape == (2_513_029,)
    set_shared(model, v + 1.0)
    assert np.allclose(get_shared(model), v + 1.0)
    set_shared(model, v)
    with pytest.raises(ValueError):
        set_shared(model, v[:-1])


def test_forward_and_loss(model):
    image, clinical, targets, delayed = next(iter(loader()))
    reg, logit = model(image, clinical)
    assert reg.shape == (4, 4) and logit.shape == (4,)
    assert torch.isfinite(multitask_loss(reg, logit, targets, delayed))


def test_local_update_moves_shared_and_batch_norm_but_not_frozen_blocks(model):
    start = get_shared(model)
    frozen_before = model.features.denseblock1.denselayer1.conv1.weight.detach().clone()
    bn_before = local_state(model)
    update, n = local_update(model, loader(), start, epochs=1, lr=0.01)
    assert n == 8 and update.shape == start.shape and update.dtype == np.float32
    assert np.isfinite(update).all() and np.linalg.norm(update) > 0
    assert torch.equal(frozen_before, model.features.denseblock1.denselayer1.conv1.weight)
    bn_after = local_state(model)
    assert any(not torch.equal(bn_before[k], bn_after[k]) for k in bn_before)
    prox, _ = local_update(model, loader(), start, epochs=1, lr=0.01, prox_mu=10.0)
    assert np.linalg.norm(prox) < np.linalg.norm(update)
    set_shared(model, start)


def test_predict_and_grad_cam(model):
    reg, prob = predict(model, loader())
    assert reg.shape == (8, 4) and prob.shape == (8,) and 0 <= prob.min() and prob.max() <= 1
    image, clinical, *_ = next(iter(loader()))
    cam = grad_cam(model, image, clinical)
    assert cam.shape == (4, 2, 2) and cam.min() >= 0 and cam.max() <= 1
    emb = image_embeddings(model, synthetic_radiographs(np.array([0, 1, 2]), size=64), batch_size=2)
    assert emb.shape == (3, 1024) and np.isfinite(emb).all()


def test_two_federated_rounds_with_fedtrustx(model):
    start = get_shared(model)
    rule = build_rule("fedtrustx")
    theta, states = run_federated(model, [loader(seed=s) for s in range(3)], rule, rounds=2, epochs=1, lr=0.01)
    assert theta.shape == start.shape and np.isfinite(theta).all() and not np.allclose(theta, start)
    assert len(states) == 3 and len(rule.audit) == 6
    set_shared(model, start)
