from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_EVENTS = ROOT / "data" / "events.csv.gz"
DEFAULT_SPLITS = ROOT / "data" / "splits.json"
EVENT_COLUMNS = ["dataset", "id", "time", "dv", "evid", "amt"]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def read_config(path: str | Path) -> dict:
    path = resolve_path(path)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def apply_model_override(config: dict, model_name: str | None) -> dict:
    config = dict(config)
    if model_name is not None:
        config["model"] = model_name
    return config


def read_events(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(resolve_path(path))
    missing = [c for c in EVENT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing event-table columns: {missing}")
    df = df.loc[:, EVENT_COLUMNS].copy()
    df["dataset"] = df["dataset"].astype(str)
    df["id"] = pd.to_numeric(df["id"], errors="raise").astype(int)
    df["time"] = pd.to_numeric(df["time"], errors="raise").astype(float)
    df["dv"] = pd.to_numeric(df["dv"], errors="raise").astype(float)
    df["evid"] = pd.to_numeric(df["evid"], errors="raise").astype(int)
    df["amt"] = pd.to_numeric(df["amt"], errors="raise").astype(float)
    return df.sort_values(["dataset", "id", "time", "evid"], kind="mergesort").reset_index(drop=True)


def device_from_config(config: dict, requested: str | None = None):
    import torch

    name = requested or str(config.get("device", "auto"))
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def load_data_from_config(config: dict, device):
    from data import make_loaders

    events = resolve_path(config.get("data_path", DEFAULT_EVENTS))
    splits = resolve_path(config.get("splits_path", DEFAULT_SPLITS))
    return make_loaders(
        events,
        config["dataset"],
        splits,
        batch_size=int(config.get("batch_size", 16)),
        device=device,
    )


def make_model(config: dict, loaders, device):
    from model import build_model

    name = config.get("model", "constrainnode_pk")
    return build_model(name, config, loaders.mu_log, loaders.sigma_log).to(device)


def cmd_list_data(args) -> None:
    df = read_events(args.events)
    rows = []
    for name, group in df.groupby("dataset", sort=True):
        rows.append({
            "dataset": name,
            "subjects": int(group.id.nunique()),
            "rows": int(group.shape[0]),
            "dose_rows": int((group.evid == 1).sum()),
            "observation_rows": int((group.evid == 0).sum()),
        })
    print(pd.DataFrame(rows).to_string(index=False))


def cmd_check_data(args) -> None:
    df = read_events(args.events)
    if not set(df.evid.unique()).issubset({0, 1}):
        raise SystemExit("evid must be 0 or 1")
    if ((df.evid == 1) & (df.amt <= 0)).any():
        raise SystemExit("dose rows must have amt > 0")
    if ((df.evid == 0) & (df.dv <= 0)).any():
        raise SystemExit("observation rows must have dv > 0")
    with open(resolve_path(args.splits), "r", encoding="utf-8") as handle:
        splits = json.load(handle)
    rows = []
    for dataset, group in df.groupby("dataset", sort=True):
        split = splits.get(dataset, {})
        rows.append({
            "dataset": dataset,
            "subjects": int(group.id.nunique()),
            "train": len(split.get("train", [])),
            "val": len(split.get("val", [])),
            "test": len(split.get("test", [])),
        })
    print(pd.DataFrame(rows).to_string(index=False))


def cmd_make_data(args) -> None:
    from data import generate_synthetic_events, make_splits, write_json

    df = generate_synthetic_events(seed=args.seed, n_subjects=args.n_subjects)
    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, compression="gzip" if str(out).endswith(".gz") else None)
    if args.splits:
        write_json(make_splits(df, seed=args.seed), resolve_path(args.splits))
    print(f"wrote {out}")


def cmd_train(args) -> None:
    from data import set_seed
    from train import calibrate_empirical_bayes, save_checkpoint, train_model, write_history

    config = apply_model_override(read_config(args.config), args.model)
    set_seed(int(config.get("seed", 1234)))
    device = device_from_config(config, args.device)
    loaders = load_data_from_config(config, device)
    model = make_model(config, loaders, device)
    history = train_model(model, loaders.train, loaders.val, config)
    calibration = calibrate_empirical_bayes(
        model,
        loaders.train,
        loaders.val,
        map_steps=int(config.get("eb_map_steps", 150)),
        lr=float(config.get("eb_lr", 5e-2)),
    )
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = config.get("model", "constrainnode_pk")
    checkpoint = out_dir / f"{model_name}.pt"
    save_checkpoint(checkpoint, model, config, history=history, calibration=calibration)
    write_history(out_dir / "history.json", history)
    print(f"wrote {checkpoint}")


def cmd_evaluate(args) -> None:
    from diagnostics import evaluate_model, write_metrics_csv
    from train import load_checkpoint

    config = apply_model_override(read_config(args.config), args.model)
    device = device_from_config(config, args.device)
    loaders = load_data_from_config(config, device)
    model = make_model(config, loaders, device)
    load_checkpoint(resolve_path(args.checkpoint), model, map_location=device)
    metrics = evaluate_model(model, loaders.test, n_sim=int(args.n_sim))
    model_name = config.get("model", "constrainnode_pk")
    if args.out:
        write_metrics_csv(metrics, resolve_path(args.out), model_name, config["dataset"])
        print(f"wrote {resolve_path(args.out)}")
    else:
        print(pd.DataFrame([{"dataset": config["dataset"], "model": model_name, **metrics}]).to_string(index=False))


def cmd_transfer(args) -> None:
    from diagnostics import evaluate_transfer
    from train import load_checkpoint

    config = apply_model_override(read_config(args.source_config), args.model)
    device = device_from_config(config, args.device)
    source_loaders = load_data_from_config(config, device)
    target_config = dict(config)
    target_config["dataset"] = args.target_dataset
    target_loaders = load_data_from_config(target_config, device)
    model = make_model(config, source_loaders, device)
    load_checkpoint(resolve_path(args.checkpoint), model, map_location=device)
    metrics = evaluate_transfer(
        model,
        source_loaders.test,
        target_loaders.test,
        n_sim=int(args.n_sim),
        map_steps=int(args.map_steps),
    )
    model_name = config.get("model", "constrainnode_pk")
    row = {"source_dataset": config["dataset"], "target_dataset": args.target_dataset, "model": model_name, **metrics}
    if args.out:
        out = resolve_path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(out, index=False)
        print(f"wrote {out}")
    else:
        print(pd.DataFrame([row]).to_string(index=False))


def cmd_paper_suite(args) -> None:
    result_dir = resolve_path(args.results)
    rows = []
    for path in sorted(result_dir.glob("*.csv")):
        df = pd.read_csv(path)
        rows.append({"file": path.name, "rows": int(df.shape[0]), "columns": int(df.shape[1])})
    print(pd.DataFrame(rows).to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ConstrainNODE-PK utilities")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list-data")
    p.add_argument("--events", default=str(DEFAULT_EVENTS))
    p.set_defaults(func=cmd_list_data)

    p = sub.add_parser("check-data")
    p.add_argument("--events", default=str(DEFAULT_EVENTS))
    p.add_argument("--splits", default=str(DEFAULT_SPLITS))
    p.set_defaults(func=cmd_check_data)

    p = sub.add_parser("make-data")
    p.add_argument("--out", default="outputs/synthetic_events.csv.gz")
    p.add_argument("--splits", default="outputs/synthetic_splits.json")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--n-subjects", type=int, default=120)
    p.set_defaults(func=cmd_make_data)

    p = sub.add_parser("train")
    p.add_argument("--config", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--model", default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--n-sim", type=int, default=500)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("transfer")
    p.add_argument("--source-config", required=True)
    p.add_argument("--target-dataset", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--n-sim", type=int, default=500)
    p.add_argument("--map-steps", type=int, default=150)
    p.set_defaults(func=cmd_transfer)

    p = sub.add_parser("paper-suite")
    p.add_argument("--results", default=str(ROOT / "results"))
    p.set_defaults(func=cmd_paper_suite)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
