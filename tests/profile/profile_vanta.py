"""Run from the VANTA repo root: uv run python profile_vanta.py --device cuda.
Profile EX07's reference training step, without changing model or optimizer.
"""
import argparse
import contextlib
import importlib.util
import os
from pathlib import Path
import time
import json
import torch
from torch.profiler import profile, ProfilerActivity, record_function
from torch.utils.data import DataLoader


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--dataset', default='diamonds')
    p.add_argument('--data-root', type=Path)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--trace-steps', type=int, default=20)
    p.add_argument('--output', type=Path, default=Path('experiments/ex07/results/profiling'))
    a = p.parse_args()
    if min(a.warmup, a.steps, a.trace_steps) < 1:
        p.error('Step counts must be positive')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = importlib.util.spec_from_file_location('_ex07_profile', a.repo / 'experiments/ex07/run_experiment.py')
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    data_module, registry = ex.protocol.backends()
    bundle = registry.load_task(a.dataset, data_root=str(a.data_root.resolve()) if a.data_root else None)
    indices = ex.protocol.split_indices(bundle, a.dataset, 901, data_module.split_indices)
    data = ex.protocol.prepare_data(bundle, indices, data_module.preprocess)
    a.output.mkdir(parents=True, exist_ok=True)
    activity = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == 'cuda' else [])
    results = []
    for family in ('rn1', 'rn4_identity'):
        def setup():
            ex.training.seed_all(1901)
            model = ex.make_model(family, 24, data).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
            loader = DataLoader(data['splits']['train']['tensor'], batch_size=128, shuffle=True,
                                generator=torch.Generator().manual_seed(1901))
            return model, optimizer, loader

        def run(traced=False):
            model, optimizer, loader = setup()
            iterator = iter(loader)
            def step(mark):
                nonlocal iterator
                with mark('01_cpu_batch'):
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        iterator = iter(loader)
                        batch = next(iterator)
                with mark('02_host_to_device'):
                    xn, xc, target = [x.to(device) for x in batch]
                with mark('03_zero_grad'):
                    optimizer.zero_grad(set_to_none=True)
                with mark('04_forward_loss'):
                    loss = (model(xn, xc) - target).square().mean()
                with mark('05_loss_finite_check'):
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite loss')
                with mark('06_backward'):
                    loss.backward()
                with mark('07_clip_and_check'):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                with mark('08_optimizer'):
                    optimizer.step()
                return len(target)

            no_mark = lambda _: contextlib.nullcontext()
            model.train()
            for _ in range(a.warmup):
                step(no_mark)
            ex.training.sync(device)
            if traced:
                with profile(activities=activity, record_shapes=True, profile_memory=True) as prof:
                    for _ in range(a.trace_steps):
                        step(record_function)
                        prof.step()
                prof.export_chrome_trace(str(a.output / f'{family}_trace.json'))
                keys = prof.key_averages()
                report = keys.table(sort_by='self_cpu_time_total', row_limit=60)
                if device.type == 'cuda':
                    report += '\n\n' + keys.table(sort_by='self_cuda_time_total', row_limit=60)
                (a.output / f'{family}_operators.txt').write_text(report)
                return
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            rows = sum(step(no_mark) for _ in range(a.steps))
            ex.training.sync(device)
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
            start = time.perf_counter()
            for split in ('train', 'val'):
                ex.training.evaluate(model, data, split, device)
            ex.training.sync(device)
            return dict(family=family, rows=rows, steps=a.steps, seconds=elapsed,
                        rows_per_second=rows/elapsed, steps_per_second=a.steps/elapsed,
                        train_val_eval_seconds=time.perf_counter()-start,
                        peak_cuda_allocated_bytes=peak)

        row = run()
        results.append(row)
        print(json.dumps(row), flush=True)
        run(traced=True)
    (a.output / 'throughput.json').write_text(json.dumps(dict(dataset=a.dataset,
        device=str(device), torch=str(torch.__version__), warmup=a.warmup,
        trace_steps=a.trace_steps, results=results), indent=2) + '\n')
    print(f'Profile outputs: {a.output.resolve()}')


if __name__ == '__main__':
    main()

