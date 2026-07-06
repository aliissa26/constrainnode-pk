from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Sequence

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import trange

LOG_TWO_PI = math.log(2.0 * math.pi)


def weighted_nll(
    model,
    batch: Sequence[dict],
    *,
    conditioned: bool = True,
    deterministic: bool = False,
    pop_only: bool = False,
    z_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = next(model.parameters()).device
    mu, log_sigma, y = model(
        batch,
        conditioned=conditioned,
        deterministic=deterministic,
        pop_only=pop_only,
        z_override=z_override,
    )
    sigma = torch.exp(log_sigma).clamp_min(1e-3)
    nll = 0.5 * (((y - mu) ** 2) / (sigma**2 + 1e-8) + 2.0 * torch.log(sigma) + LOG_TWO_PI)
    delta = torch.cat([
        model._dt_since_last_dose(s["obs_times"].to(device), s["dose_times"].to(device))
        for s in batch
    ]).to(nll.dtype)
    weights = 1.0 + 4.0 * torch.exp(-delta / 0.10)
    return (weights * nll).sum() / weights.sum(), y


@torch.no_grad()
def evaluate_loss(model, loader) -> float:
    model.eval()
    total = 0.0
    nobs = 0
    for batch in loader:
        loss, y = weighted_nll(model, batch, conditioned=True, deterministic=True)
        total += float(loss.detach()) * int(y.numel())
        nobs += int(y.numel())
    return total / max(1, nobs)


def train_model(model, train_loader, validation_loader, config: dict) -> dict[str, list[float]]:
    lr = float(config.get("lr", 5e-4))
    weight_decay = float(config.get("weight_decay", 1e-6))
    epochs = int(config.get("epochs", 150))
    clip = float(config.get("clip_grad_norm", 1.0))
    patience = int(config.get("early_stop_patience", 20))
    kl_weight = float(config.get("kl_weight", 1e-2))
    pop_weight = float(config.get("pop_loss_weight", 0.1))
    res_weight = float(config.get("res_loss_weight", 1e-4))

    opt = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(opt, mode="min", patience=5, factor=0.5)
    warmup = max(1, int(0.3 * epochs))
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    stale = 0
    history = {"train_loss": [], "validation_loss": []}

    for epoch in trange(1, epochs + 1, desc="epoch", leave=False):
        model.train()
        beta = kl_weight * min(1.0, epoch / warmup)
        total = 0.0
        nobs = 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            nll_ind, y = weighted_nll(model, batch, conditioned=True, deterministic=False)
            kl = getattr(model, "kl_sum", torch.zeros((), device=y.device)) / max(1, len(batch))
            nll_pop, _ = weighted_nll(model, batch, conditioned=False, deterministic=True, pop_only=True)
            res = getattr(model, "res_reg", torch.zeros((), device=y.device))
            loss = nll_ind + pop_weight * nll_pop + beta * kl + res_weight * res
            loss.backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            total += float(loss.detach()) * int(y.numel())
            nobs += int(y.numel())

        train_loss = total / max(1, nobs)
        val_loss = evaluate_loss(model, validation_loader)
        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)

        if val_loss < best_val - 1e-8:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    return history


def map_latents(
    model,
    loader,
    *,
    steps: int = 150,
    lr: float = 5e-2,
    prior_weight: float = 1.0,
) -> dict[int, torch.Tensor]:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    latents: dict[int, torch.Tensor] = {}
    model.eval()

    for batch in loader:
        with torch.no_grad():
            z0 = model.sample_posterior(batch, deterministic=True).detach()
            mean, _, L = model._prior_params(batch, device, dtype)
            precision = torch.cholesky_inverse(L)

        z = z0.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            nll, _ = weighted_nll(model, batch, conditioned=True, deterministic=True, z_override=z)
            diff = z - mean
            prior = 0.5 * ((diff @ precision) * diff).sum(dim=1).mean()
            loss = nll + prior_weight * prior
            loss.backward()
            torch.nn.utils.clip_grad_norm_([z], 5.0)
            opt.step()

        for subject, zi in zip(batch, z.detach()):
            latents[int(subject["id"])] = zi.detach().cpu()
    return latents


def calibrate_empirical_bayes(
    model,
    train_loader,
    validation_loader,
    *,
    map_steps: int = 150,
    lr: float = 5e-2,
) -> dict[str, float]:
    z_map = {}
    z_map.update(map_latents(model, train_loader, steps=map_steps, lr=lr))
    z_map.update(map_latents(model, validation_loader, steps=map_steps, lr=lr))

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    z_rows = []
    x_rows = []
    residuals = []
    model.eval()

    for loader in (train_loader, validation_loader):
        for batch in loader:
            z = torch.stack([z_map[int(s["id"])] for s in batch]).to(device=device, dtype=dtype)
            with torch.no_grad():
                mu, _, y = model(batch, conditioned=True, deterministic=True, z_override=z)
                residuals.append((y - mu).detach())
                x_rows.append(model._dd_feature(batch, device, dtype).detach())
                z_rows.append(z.detach())

    z_all = torch.cat(z_rows)
    x_all = torch.cat(x_rows)
    residual = torch.cat(residuals)
    sigma = torch.sqrt(torch.mean(residual**2).clamp_min(1e-8))

    with torch.no_grad():
        model.log_sigma.copy_(torch.log(sigma).to(model.log_sigma.device))
        design = torch.cat([torch.ones_like(x_all), x_all], dim=1)
        coef = torch.linalg.lstsq(design, z_all).solution
        fitted = design @ coef
        err = z_all - fitted
        cov = err.T @ err / max(1, err.shape[0] - 1)
        cov = cov + 1e-5 * torch.eye(cov.shape[0], dtype=dtype, device=device)
        L = torch.linalg.cholesky(cov)
        model.z_prior_m.copy_(coef[0])
        model.z_prior_beta.copy_(coef[1])
        model.z_prior_L.copy_(L)
        model.z_prior_s.copy_(torch.sqrt(torch.diagonal(cov)).clamp_min(1e-6))
        model.dd_mu.copy_(x_all.mean().view(()))
        model.dd_sd.copy_(x_all.std(unbiased=False).clamp_min(1e-6).view(()))

    return {"sigma_std": float(sigma.detach().cpu()), "n_map_subjects": float(z_all.shape[0])}


def save_checkpoint(
    path: str | Path,
    model,
    config: dict,
    *,
    history: dict | None = None,
    calibration: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "history": history or {},
            "calibration": calibration or {},
            "mu_log": model.mu_log,
            "sigma_log": model.sigma_log,
        },
        path,
    )


def load_checkpoint(path: str | Path, model, map_location: str | torch.device = "cpu") -> dict:
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model_state"])
    return ckpt


def write_history(path: str | Path, history: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
        handle.write("\n")
