"""Network-free synthetic protocol, actual RD architecture and backend checks."""
import importlib.util
import math
from pathlib import Path

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_test_ex071", ROOT / "experiments/ex07_1/run_experiment.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def rd():
    return ex.load_rd(ROOT)


def test_common_draw_and_training_scaling():
    a, meta_a = ex.make_data(971, 8, 2, (128, 32, 32), CPU)
    b, meta_b = ex.make_data(971, 8, 8, (128, 32, 32), CPU)
    assert meta_a["raw_sha256"] == meta_b["raw_sha256"]
    assert meta_a["target_sha256"] != meta_b["target_sha256"]
    for left, right in zip(a, b):
        torch.testing.assert_close(left[0], right[0], rtol=0, atol=0)
    x, c, y = a[0]
    assert c.shape == (128, 0)
    torch.testing.assert_close(x.mean(0), torch.zeros(8), atol=1e-6, rtol=0)
    torch.testing.assert_close(x.std(0, unbiased=False), torch.ones(8))
    torch.testing.assert_close(y.mean(), torch.tensor(0.), atol=1e-6, rtol=0)
    torch.testing.assert_close(y.std(unbiased=False), torch.tensor(1.))
    raw = x.double() * torch.tensor(meta_a["x_std"], dtype=torch.double) + torch.tensor(meta_a["x_mean"], dtype=torch.double)
    torch.testing.assert_close((raw[:, :2] * math.sqrt(3)).prod(1), y.double()*meta_a["y_std"]+meta_a["y_mean"], atol=1e-6, rtol=1e-6)
    assert meta_a["resident_bytes"] == (128+32+32)*9*4


@pytest.mark.parametrize("name,count", [("rn1",778),("rn1_wide",3082),("rd2",1547),("rd4",3085),("rd8",6161)])
def test_architecture_counts(rd, name, count):
    model = ex.make_model(rd, 8, name, 971, CPU)
    assert model.inter_map == "identity"
    assert len(model.blocks) == ex.MODELS[name][0]-1
    assert sum(p.numel() for p in model.parameters()) == count
    x = torch.randn(5, 8)
    assert model(x, torch.empty(5,0,dtype=torch.long)).shape == (5,)


def test_compiled_graph_and_gradients(rd):
    # AOT eager exercises Dynamo and AOTAutograd without GPU compiler dependency.
    ex.check_backend(rd, dict(seeds=[971], features=8, orders=[3], models=["rn1","rd4"],
                              optimizer="standard", backend="compiled"), CPU,
                     compile_backend="aot_eager")


def test_nonfinite_aborts_update(rd):
    model = ex.make_model(rd, 8, "rn1", 971, CPU)
    opt = ex.make_optimizer(model, "standard")
    state = {k:v.clone() for k,v in model.state_dict().items()}
    batch = (torch.randn(4,8), torch.empty(4,0,dtype=torch.long), torch.full((4,),float("nan")))
    with pytest.raises(FloatingPointError):
        ex.training_step(model,opt,ex.loss_function(model,"eager"),batch)
    for key, val in model.state_dict().items():
        torch.testing.assert_close(val,state[key],rtol=0,atol=0)


def test_smoke_partial_batches_resume(rd, tmp_path):
    cfg = dict(seeds=[971], orders=[2,3], features=8, models=["rn1","rd2"],
               optimizer="standard", backend="eager", train_rows=33, val_rows=16,
               test_rows=17, batch_size=16, eval_batch_size=8, epochs=2,
               patience=2, eval_every=1)
    out = tmp_path/"results"
    ex.execute(rd,cfg,out,CPU)
    result = pd.read_csv(out/"results.csv")
    assert len(result) == 4
    assert (result.updates == 6).all()
    assert len(pd.read_csv(out/"paired.csv")) == 2
    saved = (out/"results.csv").read_bytes()
    (out/"summary.csv").unlink()
    ex.execute(rd,cfg,out,CPU)
    assert (out/"results.csv").read_bytes() == saved
    assert (out/"summary.csv").exists()
    with pytest.raises(ValueError,match="Configuration"):
        ex.execute(rd,{**cfg,"epochs":3},out,CPU)


def test_argument_validation():
    with pytest.raises(SystemExit):
        ex.arguments(["--orders","9"])
    with pytest.raises(SystemExit):
        ex.arguments(["--device","cpu"])
