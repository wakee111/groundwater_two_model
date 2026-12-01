"""Necessary preflight checks, with no permanent test artifacts or training results."""
import io
import time
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baseline.data_provider.data_loader import WindowDataset
from baseline.utils.metrics import check_metric_definitions
from baseline.utils.tools import build_model, seed_all


def check_one_hot_equivalence(model, config):
    efficient = copy.deepcopy(model).cpu().double().eval()
    reference = nn.GRU(config.enc_in+config.n_wells, config.hidden_size, batch_first=True).double()
    with torch.no_grad():
        reference.weight_ih_l0.copy_(efficient.weight_ih)
        reference.weight_hh_l0.copy_(efficient.weight_hh)
        reference.bias_ih_l0.copy_(efficient.bias_ih)
        reference.bias_hh_l0.copy_(efficient.bias_hh)
    x = torch.randn(2, 7, 16, dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([0, 3206])
    full_one_hot = F.one_hot(ids, num_classes=config.n_wells).double()[:, None, :].expand(-1, 7, -1)
    y_reference, _ = reference(torch.cat((x, full_one_hot), dim=-1))
    y_reference = efficient.fc(y_reference[:, -1]).unsqueeze(-1)
    y_efficient = efficient(x, ids)
    torch.testing.assert_close(y_efficient, y_reference, rtol=1e-10, atol=1e-11)
    loss = y_efficient.square().sum()
    grad_efficient = torch.autograd.grad(loss, [x, efficient.weight_ih, efficient.weight_hh, efficient.bias_ih, efficient.bias_hh], retain_graph=True)
    grad_reference = torch.autograd.grad(y_reference.square().sum(), [x, reference.weight_ih_l0, reference.weight_hh_l0, reference.bias_ih_l0, reference.bias_hh_l0])
    for a, b in zip(grad_efficient, grad_reference):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)
    assert not torch.equal(efficient(x.detach(), ids), efficient(x.detach(), ids.flip(0)))


def preflight(config, data, device, logger, batch_size=None):
    started = time.perf_counter()
    seed_all(config.seed, strict=config.model == "GlobalLSTM")
    check_metric_definitions()
    model, provenance = build_model(config)
    if config.model == "GlobalLSTM":
        assert sum(p.numel() for p in model.parameters()) == 76300
    if config.model == "GRU_OHE":
        check_one_hot_equivalence(model, config)
    model.to(device)
    batch = batch_size or config.batch_size
    dataset = WindowDataset(data, "train")
    indices = np.linspace(0, len(dataset)-1, batch, dtype=np.int64)
    x, y, metadata = dataset[indices]
    x = x.to(device).requires_grad_(True)
    y, ids = y.to(device), metadata[:, 0].to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    output = model(x, ids)
    assert output.shape == y.shape == (batch, 12, 1)
    assert torch.isfinite(output).all()
    loss = nn.MSELoss()(output, y)
    if config.model != "Persistence":
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-4)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise AssertionError(f"Invalid/missing parameter gradient: {name}")
        channel_sensitivity = x.grad.detach().abs().sum(dim=(0, 1))
        if not torch.isfinite(channel_sensitivity).all() or not (channel_sensitivity > 0).all():
            raise AssertionError(f"Missing input channel pathway: {channel_sensitivity.tolist()}")
        optimizer.step()
        model.eval()
        with torch.inference_mode():
            expected = model(x.detach(), ids).clone()
        checkpoint = {"model_state_dict": model.state_dict(), "model_config": vars(config),
                      "best_epoch": 0, "best_validation_mse": float(loss.detach()),
                      "data_metadata": data.checkpoint_metadata()}
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, map_location="cpu", weights_only=False)
        fresh, _ = build_model(config)
        fresh.load_state_dict(restored["model_state_dict"], strict=True)
        fresh.to(device).eval()
        with torch.inference_mode():
            torch.testing.assert_close(fresh(x.detach(), ids), expected, rtol=0, atol=0)
        assert restored["data_metadata"]["well_ids"] == data.ids
        np.testing.assert_array_equal(restored["data_metadata"]["scaler_mean"].numpy(), data.mean)
        sensitivity = channel_sensitivity.cpu().tolist()
    else:
        np.testing.assert_array_equal(output.detach().cpu().numpy(), x[:, -1:, -1:].detach().cpu().numpy().repeat(12, axis=1))
        sensitivity = "last historical GWL only, as specified"
    if device.type == "cuda":
        torch.cuda.synchronize()
    details = {"model": config.model, "device": str(device), "batch_size": batch,
               "parameters": sum(p.numel() for p in model.parameters()), "input_shape": list(x.shape),
               "output_shape": list(output.shape), "finite_input_channel_gradient_sums": sensitivity,
               "checkpoint_roundtrip": "not applicable" if config.model == "Persistence" else "PASS, memory-only exact reload",
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
               "preflight_seconds": time.perf_counter()-started, "provenance": provenance}
    logger(f"PREFLIGHT_PASS {details}")
    del model, x, y, output
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return details
