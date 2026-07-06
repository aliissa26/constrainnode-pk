from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torchdiffeq import odeint
except ImportError:  # pragma: no cover
    def odeint(func, y0, t, method=None, rtol=None, atol=None):
        values = [y0]
        y = y0
        for i in range(1, int(t.numel())):
            t0 = t[i - 1]
            t1 = t[i]
            h = t1 - t0
            k1 = func(t0, y)
            k2 = func(t0 + 0.5 * h, y + 0.5 * h * k1)
            k3 = func(t0 + 0.5 * h, y + 0.5 * h * k2)
            k4 = func(t1, y + h * k3)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            values.append(y)
        return torch.stack(values, dim=0)

RAW_SIGMA_CLAMP = (-7.0, 5.0)


class ResidualDecayODE(nn.Module):
    def __init__(self, latent_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.gamma = nn.Sequential(nn.Linear(latent_dim, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.drive = nn.Sequential(
            nn.Linear(latent_dim + 3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 1),
        )

    def forward(self, t: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(t, dtype=s.dtype, device=s.device)
        tfeat = torch.stack([torch.log1p(t), 1.0 / (1.0 + t)]).view(1, 2).expand(s.size(0), -1)
        gamma = F.softplus(self.gamma(z)) + 1e-6
        drive = F.softplus(self.drive(torch.cat([s, tfeat, z], dim=-1)))
        return drive * torch.exp(-gamma * t)


class _ResidualRHS(nn.Module):
    def __init__(self, func: ResidualDecayODE, z: torch.Tensor) -> None:
        super().__init__()
        self.func = func
        self.z = z

    def forward(self, t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return self.func(t, s, self.z)


class BasePKModel(nn.Module):
    def __init__(self, latent_dim: int = 6, gru_hidden: int = 128, mu_log: float = 0.0, sigma_log: float = 1.0) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.mu_log = float(mu_log)
        self.sigma_log = float(sigma_log)
        self.gru = nn.GRU(input_size=3, hidden_size=gru_hidden, bidirectional=True)
        self.fc_mu = nn.Linear(2 * gru_hidden, self.latent_dim)
        self.fc_logvar = nn.Linear(2 * gru_hidden, self.latent_dim)
        self.log_sigma = nn.Parameter(torch.tensor(-1.86))
        self.register_buffer("z_prior_m", torch.zeros(self.latent_dim))
        self.register_buffer("z_prior_beta", torch.zeros(self.latent_dim))
        self.register_buffer("z_prior_s", torch.ones(self.latent_dim))
        self.register_buffer("z_prior_L", torch.eye(self.latent_dim))
        self.register_buffer("dd_mu", torch.tensor(0.0))
        self.register_buffer("dd_sd", torch.tensor(1.0))
        self.kl_sum = torch.tensor(0.0)
        self.res_reg = torch.tensor(0.0)

    def _dt_since_last_dose(self, t: torch.Tensor, dose_t: torch.Tensor) -> torch.Tensor:
        if dose_t.numel() == 0:
            return torch.zeros_like(t)
        idx = torch.searchsorted(dose_t, t, right=True) - 1
        idx = idx.clamp(min=0)
        return (t - dose_t[idx]).clamp_min(0.0)

    def _daily_total_dose(self, dose_t: torch.Tensor, dose_a: torch.Tensor) -> torch.Tensor:
        if dose_t.numel() == 0:
            return torch.zeros((), dtype=dose_a.dtype, device=dose_a.device)
        t0 = dose_t.min()
        mask = (dose_t >= t0) & (dose_t < t0 + 24.0)
        return dose_a[mask].sum()

    def _dd_feature(self, batch: Sequence[dict], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        vals = []
        for subj in batch:
            dt = subj["dose_times"].to(device=device, dtype=dtype)
            da = subj["dose_amts"].to(device=device, dtype=dtype)
            vals.append(torch.log1p(self._daily_total_dose(dt, da)))
        x = torch.stack(vals).view(-1, 1)
        return ((x - self.dd_mu.to(device=device, dtype=dtype)) / self.dd_sd.to(device=device, dtype=dtype).clamp_min(1e-6)).clamp(-5.0, 5.0)

    def _prior_params(self, batch: Sequence[dict], device: torch.device, dtype: torch.dtype):
        mean = self.z_prior_m.to(device=device, dtype=dtype).view(1, -1).expand(len(batch), -1)
        beta = self.z_prior_beta.to(device=device, dtype=dtype).view(1, -1)
        mean = mean + self._dd_feature(batch, device, dtype) * beta
        sd = self.z_prior_s.to(device=device, dtype=dtype).view(1, -1).expand(len(batch), -1).clamp_min(1e-6)
        L = torch.tril(self.z_prior_L.to(device=device, dtype=dtype))
        return mean, sd, L

    def encode_latent(self, batch: Sequence[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        lengths = [max(1, int(s["obs_times"].numel())) for s in batch]
        padded = torch.zeros(max(lengths), len(batch), 3, dtype=dtype, device=device)
        for i, subj in enumerate(batch):
            t = subj["obs_times"].to(device=device, dtype=dtype)
            y = subj["obs_logdv"].to(device=device, dtype=dtype)
            d = subj["dose_times"].to(device=device, dtype=dtype)
            t0 = d[0] if d.numel() else t[0]
            padded[: lengths[i], i, 0] = torch.log1p((t - t0).clamp_min(0))
            padded[: lengths[i], i, 1] = y
            padded[: lengths[i], i, 2] = torch.log1p(self._dt_since_last_dose(t, d))
        packed = nn.utils.rnn.pack_padded_sequence(padded, lengths, enforce_sorted=False)
        _, h = self.gru(packed)
        h = h.transpose(0, 1).reshape(len(batch), -1)
        return self.fc_mu(h), self.fc_logvar(h)

    def _select_z(self, batch: Sequence[dict], conditioned: bool, deterministic: bool, pop_only: bool, z_override: torch.Tensor | None) -> torch.Tensor:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        m, _, L = self._prior_params(batch, device, dtype)
        if z_override is not None:
            self.kl_sum = torch.zeros((), dtype=dtype, device=device)
            return z_override.to(device=device, dtype=dtype)
        if pop_only:
            self.kl_sum = torch.zeros((), dtype=dtype, device=device)
            return m
        if not conditioned:
            eps = torch.randn(len(batch), self.latent_dim, dtype=dtype, device=device)
            self.kl_sum = torch.zeros((), dtype=dtype, device=device)
            return m + eps @ L.T
        mu, logvar = self.encode_latent(batch)
        z = mu if deterministic else mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        var = torch.exp(logvar).clamp_min(1e-12)
        inv = torch.cholesky_inverse(L)
        logdet_p = 2.0 * torch.log(torch.diagonal(L).clamp_min(1e-12)).sum()
        logdet_q = logvar.sum(dim=1)
        trace = (var * torch.diagonal(inv).view(1, -1)).sum(dim=1)
        diff = mu - m
        quad = ((diff @ inv) * diff).sum(dim=1)
        self.kl_sum = 0.5 * ((logdet_p - logdet_q) - self.latent_dim + trace + quad).sum()
        return z

    def sample_posterior(self, batch: Sequence[dict], deterministic: bool = True) -> torch.Tensor:
        return self._select_z(batch, conditioned=True, deterministic=deterministic, pop_only=False, z_override=None)

    def sample_prior(self, batch: Sequence[dict], n: int = 1) -> torch.Tensor:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        mean, _, L = self._prior_params(batch, device, dtype)
        eps = torch.randn(int(n), len(batch), self.latent_dim, dtype=dtype, device=device)
        return mean.unsqueeze(0) + eps @ L.T

    def predict_with_z(self, batch: Sequence[dict], z: torch.Tensor, target_times: Sequence[torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        mu, _, _ = self.forward(batch, conditioned=True, deterministic=True, z_override=z, target_times=target_times)
        conc = torch.exp(mu * self.sigma_log + self.mu_log).clamp_min(1e-12)
        return mu, conc

    def _noise_logsd(self, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.log_sigma.clamp(*RAW_SIGMA_CLAMP).to(device=device, dtype=dtype).expand(n)

    def _standardise_log_conc(self, conc: torch.Tensor) -> torch.Tensor:
        return (torch.log(conc.clamp_min(1e-12)) - self.mu_log) / max(self.sigma_log, 1e-8)


class ConstrainNODEPK(BasePKModel):
    def __init__(self, latent_dim: int = 6, gru_hidden: int = 128, n_exp: int = 8, ode_hidden: int = 256, mu_log: float = 0.0, sigma_log: float = 1.0, rtol: float = 1e-6, atol: float = 1e-8, use_residual_ode: bool = True) -> None:
        super().__init__(latent_dim=latent_dim, gru_hidden=gru_hidden, mu_log=mu_log, sigma_log=sigma_log)
        self.n_exp = int(n_exp)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.use_residual_ode = bool(use_residual_ode)
        self.kernel = nn.Sequential(nn.Linear(self.latent_dim, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 1 + 2 * self.n_exp))
        self.residual = ResidualDecayODE(self.latent_dim, hidden=ode_hidden)

    def _lag_grid(self, batch: Sequence[dict], pred_times: Sequence[torch.Tensor]) -> torch.Tensor:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        chunks = [torch.zeros(1, dtype=dtype, device=device)]
        for subj, times in zip(batch, pred_times):
            d = subj["dose_times"].to(device=device, dtype=dtype)
            if d.numel() and times.numel():
                lag = (times[:, None] - d[None, :]).reshape(-1)
                chunks.append(lag[lag >= 0])
        return torch.unique(torch.cat(chunks), sorted=True)

    def _kernel_on_grid(self, lag: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        out = self.kernel(z)
        V = F.softplus(out[:, :1]) + 1e-6
        w = F.softmax(out[:, 1:1 + self.n_exp], dim=1)
        lam = F.softplus(out[:, 1 + self.n_exp:]) + 1e-6
        base = (w.unsqueeze(-1) * torch.exp(-lam.unsqueeze(-1) * lag.view(1, 1, -1))).sum(dim=1) / V
        if not self.use_residual_ode:
            self.res_reg = torch.zeros((), dtype=z.dtype, device=z.device)
            return base.clamp_min(0)
        s0 = torch.zeros(z.size(0), 1, dtype=z.dtype, device=z.device)
        if lag.numel() == 1:
            s = s0.view(1, z.size(0), 1)
        else:
            s = odeint(_ResidualRHS(self.residual, z), s0, lag, method="dopri5", rtol=self.rtol, atol=self.atol)
        self.res_reg = (s ** 2).mean()
        return base.clamp_min(0) * torch.exp(-s.squeeze(-1).permute(1, 0))

    def forward(self, batch: Sequence[dict], conditioned: bool = True, deterministic: bool = False, pop_only: bool = False, z_override: torch.Tensor | None = None, target_times: Sequence[torch.Tensor] | None = None):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        z = self._select_z(batch, conditioned, deterministic, pop_only, z_override)
        pred_times = [s["obs_times"].to(device=device, dtype=dtype) for s in batch] if target_times is None else [t.to(device=device, dtype=dtype) for t in target_times]
        lag_grid = self._lag_grid(batch, pred_times)
        g_grid = self._kernel_on_grid(lag_grid, z)
        mu, logsd, y = [], [], []
        for i, (subj, tp) in enumerate(zip(batch, pred_times)):
            d = subj["dose_times"].to(device=device, dtype=dtype)
            a = subj["dose_amts"].to(device=device, dtype=dtype)
            lag = tp[:, None] - d[None, :] if d.numel() else torch.empty(tp.numel(), 0, dtype=dtype, device=device)
            if d.numel() == 0:
                conc = torch.zeros_like(tp)
            else:
                mask = lag > 0
                idx = torch.searchsorted(lag_grid, lag.clamp_min(0).reshape(-1)).clamp_max(lag_grid.numel() - 1)
                conc = (g_grid[i, idx].reshape_as(lag) * a.view(1, -1) * mask).sum(dim=1)
            mui = self._standardise_log_conc(conc)
            mu.append(mui)
            logsd.append(self._noise_logsd(mui.numel(), device, dtype))
            y.append(subj["obs_logdv"].to(device=device, dtype=dtype) if target_times is None else torch.full_like(mui, float("nan")))
        return torch.cat(mu), torch.cat(logsd), torch.cat(y)


class KernelMLP(ConstrainNODEPK):
    def __init__(self, hidden: int = 256, **kwargs) -> None:
        kwargs["use_residual_ode"] = False
        super().__init__(**kwargs)
        self.kernel_mlp = nn.Sequential(nn.Linear(self.latent_dim + 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.volume = nn.Linear(self.latent_dim, 1)

    def _kernel_on_grid(self, lag: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B, T = z.size(0), lag.numel()
        z_rep = z[:, None, :].expand(B, T, self.latent_dim)
        tfeat = torch.stack([torch.log1p(lag), 1.0 / (1.0 + lag)], dim=1).view(1, T, 2).expand(B, T, 2)
        raw = self.kernel_mlp(torch.cat([z_rep, tfeat], dim=-1)).squeeze(-1)
        V = F.softplus(self.volume(z)) + 1e-6
        self.res_reg = torch.zeros((), dtype=z.dtype, device=z.device)
        return F.softplus(raw) / V


class DoseJumpNODE(BasePKModel):
    def __init__(self, latent_dim: int = 6, gru_hidden: int = 128, hidden: int = 128, mu_log: float = 0.0, sigma_log: float = 1.0, **_) -> None:
        super().__init__(latent_dim=latent_dim, gru_hidden=gru_hidden, mu_log=mu_log, sigma_log=sigma_log)
        self.state_dim = latent_dim
        self.drift = nn.Sequential(nn.Linear(2 * latent_dim, hidden), nn.Tanh(), nn.Linear(hidden, latent_dim))
        self.jump = nn.Sequential(nn.Linear(latent_dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, latent_dim))
        self.readout = nn.Sequential(nn.Linear(latent_dim, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, batch: Sequence[dict], conditioned: bool = True, deterministic: bool = False, pop_only: bool = False, z_override: torch.Tensor | None = None, target_times: Sequence[torch.Tensor] | None = None):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        z_all = self._select_z(batch, conditioned, deterministic, pop_only, z_override)
        pred_times = [s["obs_times"].to(device=device, dtype=dtype) for s in batch] if target_times is None else [t.to(device=device, dtype=dtype) for t in target_times]
        mu, logsd, y = [], [], []
        for i, (subj, tp) in enumerate(zip(batch, pred_times)):
            z = z_all[i:i + 1]
            state = z.clone()
            last = torch.zeros((), dtype=dtype, device=device)
            dose_t = subj["dose_times"].to(device=device, dtype=dtype)
            dose_a = subj["dose_amts"].to(device=device, dtype=dtype)
            events = [(float(t), "obs", j) for j, t in enumerate(tp.detach().cpu().tolist())]
            events += [(float(t), "dose", j) for j, t in enumerate(dose_t.detach().cpu().tolist())]
            events.sort(key=lambda x: (x[0], 0 if x[1] == "obs" else 1))
            vals = [None] * tp.numel()
            for t_float, kind, j in events:
                t = torch.tensor(t_float, dtype=dtype, device=device)
                dt = (t - last).clamp_min(0)
                state = state + dt * self.drift(torch.cat([state, z], dim=-1))
                last = t
                if kind == "dose":
                    state = state + self.jump(torch.cat([state, torch.log1p(dose_a[j]).view(1, 1)], dim=-1))
                else:
                    vals[j] = F.softplus(self.readout(state)).view(()) + 1e-12
            conc = torch.stack(vals)
            mui = self._standardise_log_conc(conc)
            mu.append(mui)
            logsd.append(self._noise_logsd(mui.numel(), device, dtype))
            y.append(subj["obs_logdv"].to(device=device, dtype=dtype) if target_times is None else torch.full_like(mui, float("nan")))
        self.res_reg = torch.zeros((), dtype=dtype, device=device)
        return torch.cat(mu), torch.cat(logsd), torch.cat(y)


def build_model(name: str, config: dict, mu_log: float, sigma_log: float) -> nn.Module:
    common = {"latent_dim": int(config.get("latent_dim", 6)), "gru_hidden": int(config.get("gru_hidden", 128)), "mu_log": mu_log, "sigma_log": sigma_log}
    key = name.lower().replace("-", "_")
    if key in {"constrainnode_pk", "constrainnode", "cnode"}:
        return ConstrainNODEPK(**common, n_exp=int(config.get("n_exp", 8)), ode_hidden=int(config.get("ode_hidden", 256)), rtol=float(config.get("rtol", 1e-6)), atol=float(config.get("atol", 1e-8)))
    if key in {"kernel_mlp", "kernelmlp"}:
        return KernelMLP(**common, hidden=int(config.get("baseline_hidden", 256)))
    if key in {"dosejump_node", "dosejump"}:
        return DoseJumpNODE(**common, hidden=int(config.get("baseline_hidden", 128)))
    raise ValueError(f"unknown model: {name}")
