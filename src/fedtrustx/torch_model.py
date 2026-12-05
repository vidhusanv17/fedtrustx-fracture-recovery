"""PyTorch version of the model: DenseNet121 image branch plus the clinical branch.

Needs the optional dependencies (pip install -e ".[torch]"). The aggregation
rules work on flat NumPy vectors, so this module only has to say which
parameters travel to the server and turn them into such a vector.

What is shared and what stays on site:
  dense blocks 1-3        frozen, never sent
  dense block 4 convs     trained, sent
  batch norm (all of it)  kept on site, as in FedBN
  projection, clinical encoder, trunk, heads   trained, sent
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import densenet121


class MultimodalRecoveryNet(nn.Module):
    def __init__(self, clinical_dim=12, pretrained=False, proj_dim=256, clinical_hidden=64, trunk=(256, 128)):
        super().__init__()
        self.features = densenet121(weights="IMAGENET1K_V1" if pretrained else None).features
        self.proj = nn.Linear(1024, proj_dim)
        self.clinical = nn.Sequential(nn.Linear(clinical_dim, clinical_hidden), nn.ReLU(),
                                      nn.Linear(clinical_hidden, clinical_hidden), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(proj_dim + clinical_hidden, trunk[0]), nn.ReLU(),
                                   nn.Linear(trunk[0], trunk[1]), nn.ReLU())
        self.reg_head = nn.Linear(trunk[1], 4)      # BHS, MRS, MRI, duration (all on the 0-1 scale)
        self.cls_head = nn.Linear(trunk[1], 1)      # delayed-recovery logit
        for name, p in self.features.named_parameters():
            if not name.startswith(("denseblock4", "norm5")):
                p.requires_grad = False

    def feature_map(self, image):
        return self.features(image)

    def head(self, feature_map, clinical):
        emb = torch.flatten(F.adaptive_avg_pool2d(torch.relu(feature_map), 1), 1)       # 1024 values
        h = self.trunk(torch.cat([torch.relu(self.proj(emb)), self.clinical(clinical)], dim=1))
        return self.reg_head(h), self.cls_head(h).squeeze(1)

    def forward(self, image, clinical):
        return self.head(self.feature_map(image), clinical)


def shared_parameter_names(model):
    """Names of the parameters that are sent to the server, in a fixed order."""
    names = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue                                   # frozen blocks
        if name.startswith("features.") and ".norm" in name or name.startswith("features.norm"):
            continue                                   # batch norm stays on site
        names.append(name)
    return names


def get_shared(model, names=None):
    """The shared parameters as one float32 vector."""
    names = names or shared_parameter_names(model)
    params = dict(model.named_parameters())
    return torch.cat([params[n].detach().reshape(-1) for n in names]).cpu().numpy().astype(np.float32, copy=False)


def set_shared(model, vector, names=None):
    names = names or shared_parameter_names(model)
    params = dict(model.named_parameters())
    if len(vector) != sum(params[n].numel() for n in names):
        raise ValueError("vector length does not match the shared parameters")
    offset = 0
    with torch.no_grad():
        for n in names:
            p = params[n]
            chunk = torch.as_tensor(np.asarray(vector[offset:offset + p.numel()]), dtype=p.dtype, device=p.device)
            p.copy_(chunk.view_as(p))
            offset += p.numel()


def local_state(model):
    """What a site keeps for itself between rounds: every batch-norm weight and statistic."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if k.startswith("features.") and "norm" in k}


def load_local_state(model, state):
    model.load_state_dict(state, strict=False)


def multitask_loss(reg, logit, targets, delayed, lambda_cls=1.0, lambda_reg=(1.0, 1.0, 1.0, 1.0), huber_delta=0.1):
    """Binary cross-entropy on the delayed-recovery label plus Huber loss on the four scaled targets."""
    bce = F.binary_cross_entropy_with_logits(logit, delayed)
    huber = F.huber_loss(reg, targets, delta=huber_delta, reduction="none").mean(dim=0)
    return lambda_cls * bce + (huber * torch.as_tensor(lambda_reg, dtype=reg.dtype, device=reg.device)).sum()


def local_update(model, loader, global_vector, *, epochs=2, lr=0.01, momentum=0.9, prox_mu=0.0,
                 device="cpu", names=None):
    """One site, one round: load the global parameters, train, return (update, records seen per epoch).

    loader yields (image, clinical, targets, delayed) batches. prox_mu > 0 adds the FedProx term.
    """
    names = names or shared_parameter_names(model)
    set_shared(model, global_vector, names)
    model.to(device).train()
    params = dict(model.named_parameters())
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr, momentum=momentum)
    anchor = [params[n].detach().clone() for n in names] if prox_mu else None
    seen = 0
    for _ in range(epochs):
        for image, clinical, targets, delayed in loader:
            image, clinical = image.to(device), clinical.to(device)
            targets, delayed = targets.to(device), delayed.to(device)
            reg, logit = model(image, clinical)
            loss = multitask_loss(reg, logit, targets, delayed)
            if prox_mu:
                loss = loss + 0.5 * prox_mu * sum(((params[n] - a) ** 2).sum() for n, a in zip(names, anchor))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            seen += len(delayed)
    update = get_shared(model, names) - np.asarray(global_vector, dtype=np.float32)
    return update, seen // max(epochs, 1)


@torch.no_grad()
def predict(model, loader, device="cpu"):
    """Predictions for a loader: regression outputs (0-1 scale) and delayed-recovery probability."""
    model.to(device).eval()
    regs, probs = [], []
    for image, clinical, *_ in loader:
        reg, logit = model(image.to(device), clinical.to(device))
        regs.append(reg.cpu().numpy())
        probs.append(torch.sigmoid(logit).cpu().numpy())
    return np.concatenate(regs), np.concatenate(probs)


@torch.no_grad()
def image_embeddings(model, images, batch_size=32, device="cpu"):
    """The 1024-value output of the image branch for an array of images (n, 3, h, w).

    The result can be stored as Cohort.embedding to run the NumPy simulator on real radiographs.
    """
    model.to(device).eval()
    out = []
    for start in range(0, len(images), batch_size):
        batch = torch.as_tensor(images[start:start + batch_size]).to(device)
        fmap = torch.relu(model.feature_map(batch))
        out.append(torch.flatten(F.adaptive_avg_pool2d(fmap, 1), 1).cpu().numpy())
    return np.concatenate(out)


def grad_cam(model, image, clinical):
    """Grad-CAM heat maps of the last feature map for the delayed-recovery output.

    Returns an array (batch, h, w) scaled to 0-1; upsample it to the image size to overlay it.
    """
    model.eval()
    with torch.enable_grad():
        fmap = model.feature_map(image.clone().requires_grad_(True))
        fmap.retain_grad()
        _, logit = model.head(fmap, clinical)
        model.zero_grad()
        logit.sum().backward()
    weights = fmap.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * fmap).sum(dim=1))
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    return cam.detach().cpu().numpy()


def run_federated(model, site_loaders, rule, *, rounds=100, epochs=2, lr=0.01, momentum=0.9, prox_mu=0.0,
                  device="cpu", on_round=None):
    """Single-process federation of the PyTorch model.

    site_loaders: one training DataLoader per site. One model object is reused;
    each site's batch-norm state is saved and restored around its turn.
    Returns the global shared vector and the list of per-site local states.
    """
    names = shared_parameter_names(model)
    theta = get_shared(model, names)
    states = [local_state(model) for _ in site_loaders]
    for t in range(1, rounds + 1):
        updates, counts = [], []
        for k, loader in enumerate(site_loaders):
            load_local_state(model, states[k])
            update, n = local_update(model, loader, theta, epochs=epochs, lr=lr, momentum=momentum,
                                     prox_mu=prox_mu, device=device, names=names)
            states[k] = local_state(model)
            updates.append(update)
            counts.append(n)
        result = rule.aggregate(np.stack(updates), counts, list(range(len(site_loaders))))
        theta = (theta + result.delta).astype(np.float32)
        if on_round:
            on_round(t, theta, result)
    set_shared(model, theta, names)
    return theta, states
