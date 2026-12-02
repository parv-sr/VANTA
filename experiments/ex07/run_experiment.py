"""Experiment 7: fixed-width compositional depth, three paired formulations."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


protocol = load("experiments/ex06/support.py", "_ex07_support")
training = load("experiments/ex06/run_experiment.py", "_ex07_training")
rd = load("VANTA_RD/model.py", "_ex07_rd")
PANEL = protocol.PANEL
FAMILIES = ("rn1", "rn4_identity", "rn4_swish")


def make_model(family, width, data):
    if family not in FAMILIES:
        raise ValueError(family)
    n, f = len(data["numeric"]), len(data["features"])
    return rd.DeepFeatureAttentionRegressor(
        num_features=f, numeric_positions=list(range(n)),
        categorical_positions=list(range(n, f)),
        categorical_cardinalities=data["cardinalities"], latent_dim=width,
        gamma_init=.1, depth=1 if family == "rn1" else 4,
        inter_map="swish" if family == "rn4_swish" else "identity",
    )


def fit_one(data, identity, cfg, device):
    training.seed_all(identity["init_seed"])
    model = make_model(identity["family"], identity["d"], data).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    loader = DataLoader(data["splits"]["train"]["tensor"], batch_size=cfg["batch_size"],
                        shuffle=True, generator=torch.Generator().manual_seed(identity["init_seed"]))
    best, best_epoch, state, updates = math.inf, 0, None, 0
    curves = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    training.sync(device)
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for xn, xc, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = (model(xn.to(device), xc.to(device)) - target.to(device)).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {identity['run_id']} epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
        if epoch == 1 or epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]:
            train = training.evaluate(model, data, "train", device)
            val = training.evaluate(model, data, "val", device)
            objective = val["NRMSE"] ** 2
            curves.append(dict(**identity, epoch=epoch, updates=updates,
                               train_RMSE=train["RMSE"], val_RMSE=val["RMSE"],
                               train_R2=train["R2"], val_R2=val["R2"]))
            if objective < best - 1e-7:
                best, best_epoch = objective, epoch
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch == 1 or epoch % 100 == 0:
                print(f"  epoch={epoch} train_RMSE={train['RMSE']:.6g} val_RMSE={val['RMSE']:.6g}", flush=True)
            if epoch - best_epoch >= cfg["patience"]:
                break
    training.sync(device)
    elapsed = time.perf_counter() - start
    if state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(state)
    row = dict(**identity, parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
               best_epoch=best_epoch, epochs_run=epoch, updates=updates, fit_seconds=elapsed,
               stop_reason="epoch_cap" if epoch == cfg["epochs"] else "early_stopping",
               peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    for part in ("train", "val", "test"):
        row.update({f"{part}_{k}": v for k, v in training.evaluate(model, data, part, device).items()})
    return row, curves


def summarize(results):
    if results.empty:
        return pd.DataFrame(columns=["record_type", "dataset"])
    rows = []
    metrics = ("test_RMSE", "test_MAE", "test_R2", "test_NRMSE", "val_RMSE",
               "parameters", "fit_seconds", "best_epoch")
    for (name, family), group in results.groupby(["dataset", "family"]):
        row = dict(record_type="model", dataset=name, family=family, n_runs=len(group))
        for metric in metrics:
            row[metric + "_mean"] = group[metric].mean()
            row[metric + "_sd"] = group[metric].std(ddof=1)
        rows.append(row)
    for name, group in results.groupby("dataset"):
        for ref, candidate in (("rn1", "rn4_identity"), ("rn1", "rn4_swish"),
                               ("rn4_identity", "rn4_swish")):
            paired = group[group.family == ref].merge(
                group[group.family == candidate], on=["split_seed", "init_seed"],
                suffixes=("_ref", "_candidate"), validate="one_to_one")
            if paired.empty:
                continue
            delta = paired.test_RMSE_candidate - paired.test_RMSE_ref
            row = dict(record_type="paired", dataset=name, reference=ref, candidate=candidate,
                       n_runs=len(paired), wins=int((delta < 0).sum()), ties=int((delta == 0).sum()))
            for metric in ("RMSE", "MAE", "R2", "NRMSE"):
                diff = paired[f"test_{metric}_candidate"] - paired[f"test_{metric}_ref"]
                row[f"test_{metric}_delta_mean"] = diff.mean()
                row[f"test_{metric}_delta_sd"] = diff.std(ddof=1)
            row["test_RMSE_percent_delta_mean"] = (100 * delta / paired.test_RMSE_ref.replace(0, np.nan)).mean()
            rows.append(row)
    return pd.DataFrame(rows)


class Store(protocol.Store):
    """Reuse EX06 lock, provenance check and resume protocol, with depth summary."""
    def flush(self):
        protocol.atomic(self.root / "learning_curves.csv", lambda p: self.curves.to_csv(p, index=False))
        protocol.atomic(self.root / "results.csv", lambda p: self.results.to_csv(p, index=False))
        protocol.atomic(self.root / "summary.csv", lambda p: summarize(self.results).to_csv(p, index=False))
        self.save()


def execute(cfg, output, device, provenance, loader=None, data_module=None):
    if loader is None or data_module is None:
        data_module, registry = protocol.backends()
        loader = lambda name: registry.load_task(name, data_root=cfg["data_root"])
    with Store(output, cfg, provenance) as store:
        for name in cfg["datasets"]:
            bundle = loader(name)
            metadata = dict(source_sha256=bundle["source_sha256"], source_slug=bundle["source_slug"],
                            features=bundle["features"], numeric=bundle["numeric"],
                            categorical=bundle["categorical"], target=bundle["target"],
                            rows=len(bundle["frame"]))
            record = store.manifest["datasets"].setdefault(name, dict(metadata=metadata, partitions={}))
            if record["metadata"] != metadata:
                raise ValueError(f"Dataset drift: {name}")
            for seed in cfg["seeds"]:
                indices = protocol.split_indices(bundle, name, seed, data_module.split_indices)
                serialized = {s: np.asarray(v, dtype=int).tolist() for s, v in indices.items()}
                data = protocol.prepare_data(bundle, indices, data_module.preprocess)
                partition = dict(indices=serialized, sha256=protocol.digest(serialized),
                                 **training.describe_partition(bundle, data, indices))
                old = record["partitions"].setdefault(str(seed), partition)
                if old != partition:
                    raise ValueError(f"Partition drift: {name}/{seed}")
                store.save()
                for family in FAMILIES:
                    identity = dict(phase="depth", dataset=name, family=family, d=cfg["width"],
                                    depth=1 if family == "rn1" else 4,
                                    inter_map="swish" if family == "rn4_swish" else "identity",
                                    split_seed=seed, init_seed=seed + 1000)
                    identity["run_id"] = protocol.digest(identity)[:24]
                    if store.completed(identity["run_id"]):
                        continue
                    print(f"{name} {family} d={cfg['width']} seed={seed}", flush=True)
                    try:
                        row, curves = fit_one(data, identity, cfg, device)
                        row.update(source_sha256=bundle["source_sha256"],
                                   split_indices_sha256=partition["sha256"],
                                   features=len(bundle["features"]), numeric_features=len(bundle["numeric"]),
                                   categorical_features=len(bundle["categorical"]))
                        store.commit(row, curves)
                    except Exception as error:
                        store.manifest["errors"][identity["run_id"]] = repr(error)
                        store.save()
                        raise
                    print(f"  saved: test_RMSE={row['test_RMSE']:.6g}", flush=True)
        store.flush()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=list(PANEL))
    p.add_argument("--seeds", nargs="+", type=int, default=[901, 902, 903])
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=80)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--weight-decay", type=float, default=.0001)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "experiments/ex07/results")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if len(set(a.seeds)) != len(a.seeds) or any(not 0 <= s < 2**32 - 11001 for s in a.seeds):
        p.error("Distinct nonnegative seeds required")
    if len(set(a.datasets)) != len(a.datasets) or ("all" in a.datasets and a.datasets != ["all"]):
        p.error("Distinct datasets or --datasets all required")
    if min(a.width, a.epochs, a.patience, a.eval_every, a.batch_size, a.threads) < 1:
        p.error("Positive dimensions and budgets required")
    if not math.isfinite(a.lr) or a.lr <= 0 or not math.isfinite(a.weight_decay) or a.weight_decay < 0:
        p.error("Invalid optimizer settings")
    if a.dry_run:
        n = 15 if a.datasets == ["all"] else len(a.datasets)
        print(f"{n} datasets x {len(a.seeds)} paired seeds x 3 models = {n*len(a.seeds)*3} fits")
        return
    _, registry = protocol.backends()
    names = list(registry.TASKS) if a.datasets == ["all"] else a.datasets
    if set(names) - set(registry.TASKS):
        p.error(f"Unknown datasets: {set(names)-set(registry.TASKS)}")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda" if a.device == "cuda" or
                          (a.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = {k: v for k, v in vars(a).items() if k not in ("output", "dry_run", "device")}
    cfg.update(datasets=names, device=str(device),
               data_root=str(a.data_root.resolve()) if a.data_root else None)
    hashes = protocol.source_hashes()
    for path in ("VANTA_RD/model.py", "experiments/ex07/run_experiment.py"):
        hashes[path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    provenance = dict(source_hashes=hashes, python=platform.python_version(),
                      torch=str(torch.__version__), numpy=np.__version__, pandas=pd.__version__,
                      sklearn=sklearn.__version__, cuda=torch.version.cuda,
                      hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine())
    execute(cfg, a.output.resolve(), device, provenance)


if __name__ == "__main__":
    main()
