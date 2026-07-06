from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import expm

EVENT_COLUMNS = ["dataset", "id", "time", "dv", "evid", "amt"]
DEFAULT_SEED = 1234


def set_seed(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def normalise_events(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in EVENT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing event-table columns: {missing}")
    out = df.loc[:, EVENT_COLUMNS].copy()
    out["dataset"] = out["dataset"].astype(str)
    out["id"] = pd.to_numeric(out["id"], errors="raise").astype(int)
    out["time"] = pd.to_numeric(out["time"], errors="raise").astype(float)
    out["dv"] = pd.to_numeric(out["dv"], errors="raise").astype(float)
    out["evid"] = pd.to_numeric(out["evid"], errors="raise").astype(int)
    out["amt"] = pd.to_numeric(out["amt"], errors="raise").astype(float)
    out = out.sort_values(["dataset", "id", "time", "evid"], kind="mergesort").reset_index(drop=True)
    return out


def validate_events(df: pd.DataFrame) -> None:
    x = normalise_events(df)
    if x.empty:
        raise ValueError("event table is empty")
    if not set(x["evid"].unique()).issubset({0, 1}):
        raise ValueError("evid must be 0 for observations or 1 for doses")
    dose = x[x.evid == 1]
    obs = x[x.evid == 0]
    if dose.empty or obs.empty:
        raise ValueError("event table must contain dose and observation rows")
    if (dose.amt <= 0).any():
        raise ValueError("dose rows must have amt > 0")
    if (obs.dv <= 0).any():
        raise ValueError("observation rows must have dv > 0")


def load_event_table(path: str | Path, dataset: str | None = None) -> pd.DataFrame:
    df = normalise_events(pd.read_csv(path))
    if dataset is not None:
        df = df[df.dataset == dataset].copy()
        if df.empty:
            raise ValueError(f"dataset not found: {dataset}")
    validate_events(df)
    return df


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    df = normalise_events(df)
    rows = []
    for name, g in df.groupby("dataset", sort=True):
        rows.append({
            "dataset": name,
            "subjects": int(g.id.nunique()),
            "rows": int(len(g)),
            "dose_rows": int((g.evid == 1).sum()),
            "observation_rows": int((g.evid == 0).sum()),
        })
    return pd.DataFrame(rows)


def make_subject_split(ids: Iterable[int], seed: int = DEFAULT_SEED) -> dict[str, list[int]]:
    ids = np.array(sorted(int(x) for x in ids), dtype=int)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(0.60 * n))
    n_val = int(round(0.20 * n))
    n_train = min(max(n_train, 1), n - 2)
    n_val = min(max(n_val, 1), n - n_train - 1)
    return {
        "train": sorted(map(int, ids[:n_train])),
        "val": sorted(map(int, ids[n_train:n_train + n_val])),
        "test": sorted(map(int, ids[n_train + n_val:])),
    }


def make_all_splits(df: pd.DataFrame, seed: int = DEFAULT_SEED) -> dict[str, dict[str, list[int]]]:
    df = normalise_events(df)
    return {name: make_subject_split(g.id.unique(), seed=seed) for name, g in df.groupby("dataset", sort=True)}


def write_splits(df: pd.DataFrame, path: str | Path, seed: int = DEFAULT_SEED) -> None:
    write_json(make_all_splits(df, seed=seed), path)


def log_standardisation(df: pd.DataFrame, train_ids: Sequence[int]) -> tuple[float, float]:
    obs = df[(df.id.isin([int(x) for x in train_ids])) & (df.evid == 0)].dv.clip(lower=1e-12)
    vals = np.log(obs.to_numpy(float))
    sd = float(vals.std(ddof=0))
    if not np.isfinite(sd) or sd < 1e-8:
        sd = 1.0
    return float(vals.mean()), sd


@dataclass(frozen=True)
class LoaderBundle:
    dataset: str
    train: DataLoader
    val: DataLoader
    test: DataLoader
    train_ids: list[int]
    val_ids: list[int]
    test_ids: list[int]
    mu_log: float
    sigma_log: float


class PKEventDataset:
    def __init__(self, df: pd.DataFrame, ids: Sequence[int], mu_log: float, sigma_log: float, device: str | torch.device = "cpu") -> None:
        import torch

        self.rows = []
        device = torch.device(device)
        keep = set(int(x) for x in ids)
        for sid, sub in df[df.id.isin(keep)].groupby("id", sort=True):
            sub = sub.sort_values(["time", "evid"], kind="mergesort")
            dose = sub[sub.evid == 1][["time", "amt"]].to_numpy(float)
            obs = sub[sub.evid == 0][["time", "dv"]].to_numpy(float)
            if len(obs) == 0:
                continue
            logdv = np.log(np.clip(obs[:, 1], 1e-12, None))
            y = (logdv - mu_log) / max(sigma_log, 1e-8)
            self.rows.append({
                "id": int(sid),
                "dose_times": torch.tensor(dose[:, 0], dtype=torch.float32, device=device),
                "dose_amts": torch.tensor(dose[:, 1], dtype=torch.float32, device=device),
                "obs_times": torch.tensor(obs[:, 0], dtype=torch.float32, device=device),
                "obs_dv": torch.tensor(obs[:, 1], dtype=torch.float32, device=device),
                "obs_logdv": torch.tensor(y, dtype=torch.float32, device=device),
            })
        if not self.rows:
            raise ValueError("no usable subjects in dataset")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return dict(self.rows[idx])


def make_loader(df: pd.DataFrame, ids: Sequence[int], mu_log: float, sigma_log: float, batch_size: int = 16, device: str | torch.device = "cpu", shuffle: bool = False) -> DataLoader:
    from torch.utils.data import DataLoader

    ds = PKEventDataset(df, ids, mu_log=mu_log, sigma_log=sigma_log, device=device)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=lambda x: x)


def make_loaders(event_path: str | Path, dataset: str, split_path: str | Path, batch_size: int = 16, device: str | torch.device = "cpu") -> LoaderBundle:
    df = load_event_table(event_path, dataset=dataset)
    splits = read_json(split_path)[dataset]
    mu, sd = log_standardisation(df, splits["train"])
    train = make_loader(df, splits["train"], mu, sd, batch_size, device=device, shuffle=True)
    val = make_loader(df, splits["val"], mu, sd, batch_size, device=device, shuffle=False)
    test = make_loader(df, splits["test"], mu, sd, batch_size, device=device, shuffle=False)
    return LoaderBundle(dataset, train, val, test, splits["train"], splits["val"], splits["test"], mu, sd)


def _cv_to_sdlog(cv: float) -> float:
    return float(math.sqrt(math.log1p(cv * cv)))


def _cov2(cv1: float, cv2: float, rho: float) -> np.ndarray:
    s1, s2 = _cv_to_sdlog(cv1), _cv_to_sdlog(cv2)
    return np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]], dtype=float)


def _jitter(base: np.ndarray, rng: np.random.Generator, tau: float) -> np.ndarray:
    x = np.asarray(base, dtype=float) + rng.normal(0.0, 1.0 / 60.0, size=len(base))
    x = np.clip(x, 1e-4, tau - 1e-4)
    x.sort()
    for i in range(1, len(x)):
        if x[i] <= x[i - 1]:
            x[i] = x[i - 1] + 1e-5
    return x


def _sample_subjects(n: int, seed: int, n_comp: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    wt = np.clip(rng.normal(70.0, 15.0, n), 40.0, 100.0)
    cov = _cov2(0.30, 0.25, 0.30)
    rows = []
    for sid, w in enumerate(wt, 1):
        e1 = rng.multivariate_normal([0, 0], cov)
        row = {"id": sid, "wt": w, "cl": 4.0 * (w / 70.0) ** 0.75 * np.exp(e1[0]), "vc": 20.0 * (w / 70.0) * np.exp(e1[1])}
        if n_comp >= 2:
            e2 = rng.multivariate_normal([0, 0], cov)
            row.update({"q1": 6.0 * (w / 70.0) ** 0.75 * np.exp(e2[0]), "vp1": 30.0 * (w / 70.0) * np.exp(e2[1])})
        if n_comp >= 3:
            e3 = rng.multivariate_normal([0, 0], cov)
            row.update({"q2": 4.0 * (w / 70.0) ** 0.75 * np.exp(e3[0]), "vp2": 25.0 * (w / 70.0) * np.exp(e3[1])})
        rows.append(row)
    return pd.DataFrame(rows)


def _unit_response(t: np.ndarray, p: pd.Series, n_comp: int) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    if n_comp == 1:
        return np.exp(-(p.cl / p.vc) * t) / p.vc
    if n_comp == 2:
        k10, k12, k21 = p.cl / p.vc, p.q1 / p.vc, p.q1 / p.vp1
        disc = max((k10 + k12 + k21) ** 2 - 4 * k10 * k21, 1e-12)
        alpha = 0.5 * ((k10 + k12 + k21) + math.sqrt(disc))
        beta = 0.5 * ((k10 + k12 + k21) - math.sqrt(disc))
        A = (alpha - k21) / max(alpha - beta, 1e-12)
        B = (beta - k21) / min(beta - alpha, -1e-12)
        return (A * np.exp(-alpha * t) + B * np.exp(-beta * t)) / p.vc
    k10, k12, k21 = p.cl / p.vc, p.q1 / p.vc, p.q1 / p.vp1
    k13, k31 = p.q2 / p.vc, p.q2 / p.vp2
    K = np.array([[-(k10 + k12 + k13), k21, k31], [k12, -k21, 0], [k13, 0, -k31]], dtype=float)
    e1 = np.array([1.0, 0.0, 0.0])
    return np.array([(expm(K * float(tt)) @ e1)[0] / p.vc for tt in t])


def simulate_linear_bolus_dataset(dataset: str, n_comp: int, regimen: str, n_subjects: int = 120, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    subjects = _sample_subjects(n_subjects, seed, n_comp)
    rng = np.random.default_rng(seed + 17 * n_comp + {"single": 1, "qd": 2, "tid": 3}[regimen])
    if regimen == "single":
        tau, nd, dose_factor, base = 24.0, 1, 5.0, np.array([0.083, 0.25, 0.5, 1, 2, 4, 6, 8, 12, 24.0])
    elif regimen == "qd":
        tau, nd, dose_factor, base = 24.0, 5, 5.0, np.array([0.083, 0.25, 0.5, 1, 2, 4, 6, 8, 12, 23.5])
    else:
        tau, nd, dose_factor, base = 8.0, 15, 5.0 / 3.0, np.array([0.02, 0.083, 0.25, 0.5, 2, 2.64, 4, 5.36, 6.64, 7.84])
    sd = _cv_to_sdlog(0.15)
    rows = []
    dts = np.arange(nd, dtype=float) * tau
    for _, p in subjects.iterrows():
        dose = float(dose_factor * p.wt)
        sid = int(p.id)
        for dt in dts:
            rows.append([dataset, sid, float(dt), 0.0, 1, dose])
        obs_t = np.concatenate([dt + _jitter(base, rng, tau) for dt in dts])
        lag = obs_t[:, None] - dts[None, :]
        mask = lag >= 0
        c = np.zeros(len(obs_t))
        for i in range(len(obs_t)):
            c[i] = dose * np.sum(_unit_response(np.clip(lag[i, mask[i]], 0, None), p, n_comp))
        c = np.clip(c, 1e-12, None) * np.exp(rng.normal(0, sd, len(c)))
        for t, y in zip(obs_t, c):
            rows.append([dataset, sid, float(t), float(y), 0, 0.0])
    return normalise_events(pd.DataFrame(rows, columns=EVENT_COLUMNS))


def generate_simulated_events(seed: int = DEFAULT_SEED, n_subjects: int = 120) -> pd.DataFrame:
    specs = [
        ("drug1c_single", 1, "single"), ("drug1c_multi_qd", 1, "qd"), ("drug1c_multi_tid", 1, "tid"),
        ("drug2c_single", 2, "single"), ("drug2c_multi_qd", 2, "qd"), ("drug2c_multi_tid", 2, "tid"),
        ("drug3c_single", 3, "single"), ("drug3c_multi_qd", 3, "qd"), ("drug3c_multi_tid", 3, "tid"),
    ]
    return normalise_events(pd.concat([simulate_linear_bolus_dataset(*s, n_subjects=n_subjects, seed=seed) for s in specs], ignore_index=True))

# Public aliases kept for the command-line code.
def load_events(path: str | Path, dataset: str | None = None) -> pd.DataFrame:
    return load_event_table(path, dataset=dataset)


def make_splits(df: pd.DataFrame, seed: int = DEFAULT_SEED) -> dict[str, dict[str, list[int]]]:
    return make_all_splits(df, seed=seed)


def generate_synthetic_events(seed: int = DEFAULT_SEED, n_subjects: int = 120) -> pd.DataFrame:
    return generate_simulated_events(seed=seed, n_subjects=n_subjects)


def move_batch(batch: Sequence[dict], device: str | torch.device) -> list[dict]:
    import torch

    device = torch.device(device)
    out = []
    for subject in batch:
        moved = {}
        for key, value in subject.items():
            moved[key] = value.to(device) if torch.is_tensor(value) else value
        out.append(moved)
    return out

