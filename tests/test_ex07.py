"""Network-free architecture and paired-summary checks for Experiment 7."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_test_ex07", ROOT / "experiments/ex07/run_experiment.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

DATA = dict(numeric=["a", "b"], features=["a", "b", "c"], cardinalities=[4])


def inputs():
    return torch.tensor([[.4, -1.], [1., .3], [-.5, .9]]), torch.tensor([[1], [2], [0]])


def model(family):
    torch.manual_seed(123)
    return ex.make_model(family, 4, DATA)


def test_depth_one_exact_rn():
    m = model("rn1")
    torch.manual_seed(123)
    rn = ex.protocol.make_model("rn", 4, DATA)
    for k, v in rn.state_dict().items():
        torch.testing.assert_close(v, m.state_dict()[k], rtol=0, atol=0)
    torch.testing.assert_close(m(*inputs()), rn(*inputs()), rtol=0, atol=0)


def test_same_initialization_and_parameter_counts():
    a, b, c = (model(f) for f in ex.FAMILIES)
    for k, v in a.state_dict().items():
        torch.testing.assert_close(v, b.state_dict()[k], rtol=0, atol=0)
    for k, v in b.state_dict().items():
        torch.testing.assert_close(v, c.state_dict()[k], rtol=0, atol=0)
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(b) == count(c) == count(a) + 3 * (4*3*4 + 1)


@pytest.mark.parametrize("family", ex.FAMILIES)
def test_explicit_reference_and_gradients(family):
    m = model(family)
    xn, xc = inputs()
    q, k, z = m.project(xn, xc)
    z = z + m.gamma * ((q @ k.transpose(-1, -2)) @ z.unsqueeze(-1)).squeeze(-1) / 3**.5
    for block in m.blocks:
        z = m.activation(z)
        q, k = block.project(z)
        z = z + block.gamma * ((q @ k.transpose(-1, -2)) @ z.unsqueeze(-1)).squeeze(-1) / 3**.5
    expected = m.readout(z).squeeze(-1)
    pred = m(xn, xc)
    assert pred.shape == (3,)
    torch.testing.assert_close(pred, expected)
    pred.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_swish_applied_only_between_blocks():
    m = model("rn4_swish")
    calls = []
    hook = m.activation.register_forward_hook(lambda *args: calls.append(1))
    m(*inputs())
    hook.remove()
    assert len(calls) == 3
    assert not torch.allclose(m(*inputs()), model("rn4_identity")(*inputs()))


def test_paired_summary():
    rows = []
    for seed in (901, 902, 903):
        for family, error in zip(ex.FAMILIES, (3., 2., 1.)):
            rows.append(dict(dataset="fixture", family=family, split_seed=seed, init_seed=seed+1000,
                             test_RMSE=error, test_MAE=error, test_R2=0., test_NRMSE=error,
                             val_RMSE=error, parameters=10, fit_seconds=1., best_epoch=2))
    summary = ex.summarize(pd.DataFrame(rows))
    pairs = summary[summary.record_type == "paired"]
    assert len(pairs) == 3
    assert (pairs.n_runs == 3).all() and (pairs.wins == 3).all()
    assert set(pairs.test_RMSE_delta_mean) == {-1., -2.}
