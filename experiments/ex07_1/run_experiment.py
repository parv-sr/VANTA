"""EX07.1: continuous product targets, depth-only expressivity and GPU execution.
Run from VANTA root. Uses the existing VANTA-RD model, identity inter-block maps.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"rn1": (1, 24), "rn1_wide": (1, 96), "rd2": (2, 24),
          "rd4": (4, 24), "rd8": (8, 24)}
ORDERS = [2, 3, 4, 6, 8]
SEEDS = [971, 972, 973]


def load_rd(repo):
    spec = importlib.util.spec_from_file_location("_rd_ex071", repo / "VANTA_RD/model.py")
    if spec is None or spec.loader is None:
        raise ImportError("Cannot import VANTA-RD")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_data(seed, features, order, sizes, device):
    # Common independent draws for every model and order at a given seed.
    raw = np.random.default_rng(seed).uniform(-1, 1, size=(sum(sizes), features))
    target = np.prod(raw[:, :order] * math.sqrt(3), axis=1)
    n = sizes[0]
    xmean, xstd = raw[:n].mean(0), raw[:n].std(0)
    ymean, ystd = float(target[:n].mean()), float(target[:n].std())
    if np.any(xstd <= 0) or ystd <= 0:
        raise ValueError("Degenerate synthetic training distribution")
    x = torch.as_tensor((raw - xmean) / xstd, dtype=torch.float32, device=device)
    y = torch.as_tensor((target - ymean) / ystd, dtype=torch.float32, device=device)
    c = torch.empty((len(x), 0), dtype=torch.long, device=device)
    meta = dict(raw_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                target_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
                x_mean=xmean.tolist(), x_std=xstd.tolist(), y_mean=ymean, y_std=ystd,
                resident_bytes=sum(t.numel() * t.element_size() for t in (x, c, y)))
    return tuple(zip(x.split(sizes), c.split(sizes), y.split(sizes))), meta


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_model(rd, features, name, seed, device):
    depth, width = MODELS[name]
    torch.manual_seed(seed + 1000)
    return rd.DeepFeatureAttentionRegressor(
        num_features=features, numeric_positions=list(range(features)),
        categorical_positions=[], categorical_cardinalities=[], latent_dim=width,
        depth=depth, inter_map="identity", gamma_init=.1).to(device)


def make_optimizer(model, kind):
    return torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001,
                             fused=(kind == "fused"),
                             foreach=False if kind == "fused" else None)


def loss_function(model, backend, *, compile_backend="inductor"):
    def loss_fn(x, c, y):
        pred = model(x, c)
        return (pred - y).square().mean(), pred
    if backend == "compiled":
        # AOTAutograd compiles the backward graph as well as the loss/forward.
        # fullgraph rejects graph breaks; do not silently benchmark eager fallback.
        kwargs = {"mode": "default"} if compile_backend == "inductor" else {}
        return torch.compile(loss_fn, backend=compile_backend, fullgraph=True,
                             dynamic=None, **kwargs)
    return loss_fn


def training_step(model, optimizer, loss_fn, batch):
    optimizer.zero_grad(set_to_none=True)
    loss, pred = loss_fn(*batch)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=False)
    # Keep fail-fast checks, but combine loss and gradient checks into one host sync.
    # No update is performed on invalid gradients. Do not silently skip batches.
    if not bool(torch.isfinite(loss.detach()) & torch.isfinite(norm)):
        raise FloatingPointError("Nonfinite loss or gradient norm; optimizer update aborted")
    optimizer.step()
    return loss.detach(), norm.detach(), pred.detach()


@torch.inference_mode()
def metrics(model, data, meta, batch_size=2048):
    model.eval()
    x, c, y = data
    # Bounded inference workspace; no CPU transfer of individual predictions.
    pred = torch.cat([model(xx, cc) for xx, cc in zip(x.split(batch_size), c.split(batch_size))])
    p = pred.double() * meta["y_std"] + meta["y_mean"]
    t = y.double() * meta["y_std"] + meta["y_mean"]
    mse = (p - t).square().mean()
    variance = (t - t.mean()).square().mean()
    # Projection onto the known normalized product, estimated on this split.
    values = torch.stack((mse.sqrt(), 1 - mse / variance,
                          1 - t.square().mean() / variance,
                          (p * t).sum() / t.square().sum(), variance)).cpu().tolist()
    if not all(math.isfinite(v) for v in values) or values[-1] <= 0:
        raise FloatingPointError("Nonfinite metrics or zero target variance")
    return dict(zip(("rmse", "r2", "zero_r2", "product_projection", "target_variance"), values))


def fit_one(rd, parts, meta, identity, cfg, device):
    name, seed = identity["model"], identity["seed"]
    model = make_model(rd, cfg["features"], name, seed, device)
    optimizer = make_optimizer(model, cfg["optimizer"])
    loss_fn = loss_function(model, cfg["backend"])
    generator = torch.Generator(device=device).manual_seed(seed + 1000)
    x, c, y = parts[0]
    best, best_epoch, state, curves, updates = math.inf, 0, None, [], 0
    first_step, train_time, eval_time = None, 0., 0.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        sync(device)
        epoch_start = time.perf_counter()
        # Fully device-resident shuffle and gather. Keep the final partial batch.
        for idx in torch.randperm(len(x), generator=generator, device=device).split(cfg["batch_size"]):
            if updates == 0:
                sync(device)
                first_start = time.perf_counter()
            training_step(model, optimizer, loss_fn, (x[idx], c[idx], y[idx]))
            updates += 1
            if first_step is None:
                sync(device)
                first_step = time.perf_counter() - first_start
        sync(device)
        train_time += time.perf_counter() - epoch_start
        if epoch == 1 or epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]:
            t0 = time.perf_counter()
            train = metrics(model, parts[0], meta, cfg["eval_batch_size"])
            val = metrics(model, parts[1], meta, cfg["eval_batch_size"])
            curves.append(dict(**identity, epoch=epoch, updates=updates,
                               train_r2=train["r2"], val_r2=val["r2"],
                               train_rmse=train["rmse"], val_rmse=val["rmse"]))
            if val["rmse"] < best:
                best, best_epoch = val["rmse"], epoch
                # Small model checkpoint on CPU, not a second model on GPU.
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            sync(device)
            eval_time += time.perf_counter() - t0
            if epoch == 1 or epoch % 50 == 0:
                print(f"  epoch={epoch} val_R2={val['r2']:.6f} val_RMSE={val['rmse']:.6g}", flush=True)
            if epoch - best_epoch >= cfg["patience"]:
                break
    if state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(state)
    result = dict(**identity, parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  best_epoch=best_epoch, epochs_run=epoch, updates=updates,
                  stop_reason="epoch_cap" if epoch == cfg["epochs"] else "early_stopping",
                  backend=cfg["backend"], optimizer=cfg["optimizer"],
                  resident_bytes=meta["resident_bytes"], first_step_seconds=first_step,
                  train_seconds=train_time, evaluation_seconds=eval_time)
    t0 = time.perf_counter()
    for label, part in zip(("train", "val", "test"), parts):
        result.update({label + "_" + k: v for k, v in metrics(model, part, meta, cfg["eval_batch_size"]).items()})
    sync(device)
    result["final_evaluation_seconds"] = time.perf_counter() - t0
    result["seconds"] = time.perf_counter() - start
    # First step includes compilation on cache misses, not pure compilation time.
    # Other shape-specialization costs, if any, remain in steady timing.
    remaining = train_time - first_step
    first_rows = min(len(x), cfg["batch_size"])
    result["steps_per_second_excluding_first"] = (updates - 1) / remaining if updates > 1 and remaining > 0 else None
    result["rows_per_second_excluding_first"] = (epoch * len(x) - first_rows) / remaining if updates > 1 and remaining > 0 else None
    result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    result["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    return result, curves


def check_backend(rd, cfg, device, *, compile_backend="inductor"):
    """Same batches, forward predictions, gradients and three optimizer updates."""
    parts, _ = make_data(cfg["seeds"][0], cfg["features"], cfg["orders"][0], (64, 16, 16), device)
    x, c, y = parts[0]
    for name in cfg["models"]:
        ref = make_model(rd, cfg["features"], name, cfg["seeds"][0], device)
        fast = make_model(rd, cfg["features"], name, cfg["seeds"][0], device)
        ref_opt, fast_opt = make_optimizer(ref, "standard"), make_optimizer(fast, cfg["optimizer"])
        ref_loss, fast_loss = loss_function(ref, "eager"), loss_function(fast, cfg["backend"], compile_backend=compile_backend)
        for i in range(3):
            batch = (x[i*16:(i+1)*16], c[i*16:(i+1)*16], y[i*16:(i+1)*16])
            l0, n0, p_ref = training_step(ref, ref_opt, ref_loss, batch)
            l1, n1, p_fast = training_step(fast, fast_opt, fast_loss, batch)
            torch.testing.assert_close(p_ref, p_fast, rtol=2e-4, atol=2e-5)
            torch.testing.assert_close(l0, l1, rtol=2e-4, atol=2e-5)
            torch.testing.assert_close(n0, n1, rtol=2e-4, atol=2e-5)
            for (k0, p0), (k1, p1) in zip(ref.named_parameters(), fast.named_parameters()):
                assert k0 == k1
                torch.testing.assert_close(p0.grad, p1.grad, rtol=2e-4, atol=2e-5, msg=f"{name} gradient {k0}")
                torch.testing.assert_close(p0, p1, rtol=2e-4, atol=2e-5, msg=f"{name} parameter {k0}")
        print(f"Backend check passed: {name} (3 updates)", flush=True)


def atomic_json(path, payload):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as out:
        json.dump(payload, out, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)


@contextlib.contextmanager
def locked_output(output):
    output.mkdir(parents=True, exist_ok=True)
    fd = os.open(output, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def summarize(records, output):
    fits = [json.loads(f.read_text()) for f in sorted(records.glob("*.json"))]
    if not fits:
        return
    table = pd.DataFrame([f["result"] for f in fits])
    curves = pd.DataFrame([r for f in fits for r in f["curves"]])
    summary = table.groupby(["order", "model", "depth", "width"]).agg(
        n_runs=("seed", "count"), test_r2_mean=("test_r2", "mean"),
        test_r2_sd=("test_r2", "std"), test_rmse_mean=("test_rmse", "mean"),
        test_rmse_sd=("test_rmse", "std"), test_zero_r2_mean=("test_zero_r2", "mean"),
        test_product_projection_mean=("test_product_projection", "mean"),
        parameters=("parameters", "first"), seconds_mean=("seconds", "mean"),
        rows_per_second_mean=("rows_per_second_excluding_first", "mean")).reset_index()
    pairs = []
    for order, group in table.groupby("order"):
        for ref, candidate in [("rn1", m) for m in MODELS if m != "rn1"] + [("rn1_wide", "rd4")]:
            pair = group[group.model == ref].merge(group[group.model == candidate], on="seed",
                    suffixes=("_ref", "_candidate"), validate="one_to_one")
            if pair.empty:
                continue
            delta = pair.test_r2_candidate - pair.test_r2_ref
            pairs.append(dict(order=order, reference=ref, candidate=candidate, n_runs=len(pair),
                              r2_delta_mean=delta.mean(), r2_delta_sd=delta.std(ddof=1),
                              rmse_delta_mean=(pair.test_rmse_candidate-pair.test_rmse_ref).mean(),
                              wins=int((delta > 0).sum())))
    paired = pd.DataFrame(pairs, columns=["order", "reference", "candidate", "n_runs", "r2_delta_mean",
                                          "r2_delta_sd", "rmse_delta_mean", "wins"])
    for name, frame in [("results", table), ("learning_curves", curves), ("summary", summary), ("paired", paired)]:
        temp = output / (name + ".csv.tmp")
        frame.to_csv(temp, index=False)
        os.replace(temp, output / (name + ".csv"))


def execute(rd, cfg, output, device):
    with locked_output(output):
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest["config"] != cfg:
                raise ValueError("Configuration/source/environment changed: choose a new --output")
        else:
            if any(output.iterdir()):
                raise ValueError("New run requires empty output directory")
            manifest = dict(config=cfg, datasets={}, errors={})
            atomic_json(manifest_path, manifest)
        records = output / "completed"
        records.mkdir(exist_ok=True)
        summarize(records, output)
        sizes = [cfg[k] for k in ("train_rows", "val_rows", "test_rows")]
        # Model outer loop reuses same compiled specialization across orders/seeds.
        # Only one synthetic partition is resident at a time; RNG recreates it exactly.
        for name in cfg["models"]:
            depth, width = MODELS[name]
            for order in cfg["orders"]:
                for seed in cfg["seeds"]:
                    key = f"order{order}_{name}_seed{seed}"
                    path = records / (key + ".json")
                    if path.exists():
                        continue
                    parts, meta = make_data(seed, cfg["features"], order, sizes, device)
                    data_key = f"order{order}_seed{seed}"
                    if manifest["datasets"].setdefault(data_key, meta) != meta:
                        raise ValueError(f"Synthetic data drift: {data_key}")
                    atomic_json(manifest_path, manifest)
                    identity = dict(order=order, model=name, depth=depth, width=width, seed=seed,
                                    data_sha256=meta["raw_sha256"], target_sha256=meta["target_sha256"])
                    print(f"{key} depth={depth} width={width}", flush=True)
                    try:
                        result, curves = fit_one(rd, parts, meta, identity, cfg, device)
                        atomic_json(path, dict(result=result, curves=curves))
                        manifest["errors"].pop(key, None)
                        atomic_json(manifest_path, manifest)
                    except Exception as err:
                        manifest["errors"][key] = repr(err)
                        atomic_json(manifest_path, manifest)
                        raise
                    finally:
                        del parts
                    summarize(records, output)
                    print(f"  test R2={result['test_r2']:.6f}; {result['seconds']:.2f}s; "
                          f"first step {result['first_step_seconds']:.2f}s", flush=True)
        summarize(records, output)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--backend", choices=["compiled", "eager"], default="compiled")
    p.add_argument("--optimizer", choices=["fused", "standard"], default="fused")
    p.add_argument("--orders", type=int, nargs="+", default=ORDERS)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--features", type=int, default=8)
    p.add_argument("--train-rows", type=int, default=8192)
    p.add_argument("--val-rows", type=int, default=2048)
    p.add_argument("--test-rows", type=int, default=16384)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--eval-batch-size", type=int, default=2048)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path, default=ROOT / "experiments/ex07/results/synthetic_7_1")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--check-backend", action="store_true", help="Check numerical equivalence, then exit")
    a = p.parse_args(argv)
    if any(not 2 <= n <= a.features for n in a.orders) or min(a.train_rows, a.val_rows, a.test_rows) < 2:
        p.error("Invalid orders or split sizes")
    if min(a.epochs, a.patience, a.batch_size, a.eval_batch_size, a.eval_every, a.threads) < 1 or any(s < 0 or s >= 2**32-1000 for s in a.seeds):
        p.error("Invalid training settings or seeds")
    if any(len(set(v)) != len(v) for v in (a.orders, a.seeds, a.models)):
        p.error("Duplicate orders, seeds or models")
    if a.device == "cpu" and a.optimizer == "fused":
        p.error("CPU reference requires --optimizer standard")
    return a


def main(argv=None):
    a = arguments(argv)
    print(f"{len(a.orders)*len(a.seeds)*len(a.models)} fits; {a.features} features; identity maps; "
          f"{a.backend}/{a.optimizer}; {a.device}", flush=True)
    if a.dry_run:
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    # Five model shapes and possibly partial batches; avoid default specialization
    # cap causing an eager fallback. Fullgraph still raises on unsupported ops.
    if a.backend == "compiled":
        config = torch._dynamo.config
        limit = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
        setattr(config, limit, max(getattr(config, limit), 64))
    rd = load_rd(a.repo.resolve())
    cfg = {k: v for k, v in vars(a).items() if k not in ("repo", "output", "dry_run", "check_backend")}
    cfg.update(model_settings={k: list(MODELS[k]) for k in a.models}, torch=str(torch.__version__),
               numpy=np.__version__, pandas=pd.__version__, python=platform.python_version(),
               cuda=torch.version.cuda, hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
               source_hashes={str(path): hashlib.sha256((a.repo/path).read_bytes()).hexdigest()
                              for path in ("VANTA_R/model.py", "VANTA_RN/model.py", "VANTA_RD/model.py", "uv.lock")},
               runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if a.check_backend:
        check_backend(rd, cfg, device)
        return
    execute(rd, cfg, a.output.resolve(), device)


if __name__ == "__main__":
    main()
