from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from train import map_latents


def logrmse(observed: np.ndarray, predicted: np.ndarray) -> float:
    obs = np.log(np.clip(np.asarray(observed, float), 1e-12, None))
    pred = np.log(np.clip(np.asarray(predicted, float), 1e-12, None))
    return float(np.sqrt(np.mean((obs - pred) ** 2)))


def auc(time: np.ndarray, conc: np.ndarray) -> float:
    order = np.argsort(np.asarray(time, float))
    return float(np.trapz(np.asarray(conc, float)[order], np.asarray(time, float)[order]))


def mdape(true: np.ndarray, pred: np.ndarray) -> float:
    true = np.asarray(true, float)
    pred = np.asarray(pred, float)
    keep = np.isfinite(true) & np.isfinite(pred) & (np.abs(true) > 1e-12)
    if not keep.any():
        return float("nan")
    return float(np.median(np.abs((pred[keep] - true[keep]) / true[keep])) * 100.0)


def _batch_observed(batch: list[dict]) -> np.ndarray:
    return np.concatenate([s["obs_dv"].detach().cpu().numpy() for s in batch])


def collect_predictions(model, loader, z_by_id: dict[int, torch.Tensor] | None = None) -> pd.DataFrame:
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    rows = []
    with torch.no_grad():
        for batch in loader:
            if z_by_id is None:
                z = model.sample_posterior(batch, deterministic=True)
            else:
                z = torch.stack([z_by_id[int(s["id"])] for s in batch]).to(device=device, dtype=dtype)
            _, pred = model.predict_with_z(batch, z)
            cursor = 0
            for subject in batch:
                n = int(subject["obs_times"].numel())
                time = subject["obs_times"].detach().cpu().numpy()
                obs = subject["obs_dv"].detach().cpu().numpy()
                p = pred[cursor:cursor + n].detach().cpu().numpy()
                cursor += n
                for ti, yi, pi in zip(time, obs, p):
                    rows.append({"id": int(subject["id"]), "time": float(ti), "observed": float(yi), "predicted": float(pi)})
    return pd.DataFrame(rows)


def ipred_metrics(predictions: pd.DataFrame) -> dict[str, float]:
    auc_true = []
    auc_pred = []
    cmax_true = []
    cmax_pred = []
    for _, group in predictions.groupby("id", sort=False):
        auc_true.append(auc(group["time"].to_numpy(), group["observed"].to_numpy()))
        auc_pred.append(auc(group["time"].to_numpy(), group["predicted"].to_numpy()))
        cmax_true.append(float(group["observed"].max()))
        cmax_pred.append(float(group["predicted"].max()))
    return {
        "logrmse_ipred": logrmse(predictions["observed"].to_numpy(), predictions["predicted"].to_numpy()),
        "mdape_auc_pct": mdape(np.asarray(auc_true), np.asarray(auc_pred)),
        "mdape_cmax_pct": mdape(np.asarray(cmax_true), np.asarray(cmax_pred)),
    }


def pop_metrics(model, loader, n_sim: int = 500) -> dict[str, float]:
    model.eval()
    obs_blocks = []
    sim_blocks = []
    sigma = float(torch.exp(model.log_sigma).detach().cpu()) * float(model.sigma_log)
    rng = np.random.default_rng(1234)

    with torch.no_grad():
        for batch in loader:
            obs_blocks.append(np.log(np.clip(_batch_observed(batch), 1e-12, None)))
            samples = []
            z_samples = model.sample_prior(batch, n=int(n_sim))
            for i in range(int(n_sim)):
                mu, _ = model.predict_with_z(batch, z_samples[i])
                log_pred = mu.detach().cpu().numpy() * float(model.sigma_log) + float(model.mu_log)
                log_pred = log_pred + rng.normal(0.0, sigma, size=log_pred.shape[0])
                samples.append(log_pred)
            sim_blocks.append(np.vstack(samples))

    observed = np.concatenate(obs_blocks)
    simulated = np.concatenate(sim_blocks, axis=1)
    lo = np.quantile(simulated, 0.025, axis=0)
    hi = np.quantile(simulated, 0.975, axis=0)
    ranks = (simulated < observed[None, :]).sum(axis=0)
    u = np.clip((ranks + 0.5) / (simulated.shape[0] + 1.0), 1e-6, 1.0 - 1e-6)
    z = norm.ppf(u)
    return {
        "pi95_pct": float(((observed >= lo) & (observed <= hi)).mean() * 100.0),
        "npde_mean": float(z.mean()),
        "npde_sd": float(z.std(ddof=1)),
    }


def evaluate_model(model, loader, n_sim: int = 500) -> dict[str, float]:
    metrics = ipred_metrics(collect_predictions(model, loader))
    metrics.update(pop_metrics(model, loader, n_sim=n_sim))
    return metrics


def evaluate_transfer(model, source_loader, target_loader, n_sim: int = 500, map_steps: int = 150) -> dict[str, float]:
    z_source = map_latents(model, source_loader, steps=map_steps)
    metrics = ipred_metrics(collect_predictions(model, target_loader, z_by_id=z_source))
    metrics.update(pop_metrics(model, target_loader, n_sim=n_sim))
    return metrics


def write_metrics_csv(metrics: dict[str, float], path: str | Path, model_name: str, dataset: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"dataset": dataset, "model": model_name, **metrics}
    pd.DataFrame([row]).to_csv(path, index=False)
