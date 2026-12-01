"""Unified training and evaluation entry point for self-developed groundwater models.

Strictly follows the common GEMS-GER protocol (3,207 wells, 52->12, 16 pure dynamic
channels, training-only Z-score, equal-weight 12-week MSE, per-well original-unit
evaluation). Dynamically loads `<exp-dir>/model.py` with its own optional `layers/`.
"""
import argparse
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.dont_write_bytecode = True

PROJECT = Path(__file__).resolve().parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
from torch import nn

from data_provider.data_loader import GroundwaterData, WindowDataset, make_loader
from utils.metrics import check_metric_definitions, evaluate_split
from utils.tools import (
    EarlyStopping,
    learning_rate,
    load_experiment_model,
    log,
    model_lock,
    require_environment,
    seed_all,
    sha256,
    wait_for_gpu,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-dir", required=True, help="Experiment directory containing model.py (e.g. experiment/delta_prediction)")
    p.add_argument("--checkpoint", default=None, help="Optional checkpoint path override")
    p.add_argument("--lock-file", default=None, help="Optional lock file path for duplicate-submission guard")
    p.add_argument("--seq-len", type=int, choices=[52], default=52)
    p.add_argument("--pred-len", type=int, choices=[12], default=12)
    p.add_argument("--enc-in", type=int, choices=[16], default=16)
    p.add_argument("--c-out", type=int, choices=[1], default=1)
    p.add_argument("--target", choices=["GWL"], default="GWL")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--minimum-lr", type=float, default=0.0)
    p.add_argument("--lr-schedule", choices=["global_lstm", "cosine", "constant"], default="global_lstm")
    p.add_argument("--adam-epsilon", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=0.0)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--model-kwargs", default="{}", help="Optional JSON dict of experiment-specific hyperparameters")
    p.add_argument("--strict-determinism", action="store_true", help="Fail instead of warn on nondeterministic CUDA ops")
    p.add_argument("--gpu-candidates", default="0,1")
    p.add_argument("--eval-split", choices=["val", "test", "both"], default="both")
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--check-device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--check-gpu", type=int, default=0)
    p.add_argument("--check-batch-size", type=int, default=8)
    args = p.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.check_batch_size) < 1 or args.workers < 0:
        p.error("positive epochs/patience/batch sizes and nonnegative workers required")
    if not 0 <= args.minimum_lr <= args.learning_rate or args.learning_rate <= 0:
        p.error("require 0 <= minimum-lr <= positive learning-rate")
    extra = json.loads(args.model_kwargs)
    if not isinstance(extra, dict):
        p.error("--model-kwargs must decode to a JSON object")
    args.extra = extra
    for k, v in extra.items():
        if not hasattr(args, k):
            setattr(args, k, v)
    return args


def preflight(config, exp_dir, data, device, batch_size=8):
    check_metric_definitions()
    seed_all(config.seed, strict=config.strict_determinism)
    model, provenance = load_experiment_model(exp_dir, config)
    model = model.to(device)
    sig = inspect.signature(model.forward)
    required_params = [
        p for p in sig.parameters.values() if p.default is inspect.Parameter.empty
    ]
    if len(required_params) != 1:
        raise ValueError(f"Model forward must take only dynamic tensor x; got {sig}")

    ds = WindowDataset(data, "train")
    x, y, _ = ds[np.arange(batch_size)]
    x = x.to(device).requires_grad_(True)
    y = y.to(device)

    model.eval()
    with torch.no_grad():
        out1 = model(x.detach())
        out2 = model(x.detach())
    if out1.shape != (batch_size, config.pred_len, 1):
        raise ValueError(f"Unexpected output shape {tuple(out1.shape)}")
    if not torch.isfinite(out1).all():
        raise FloatingPointError("Nonfinite model output in preflight")
    torch.testing.assert_close(out1, out2, rtol=1e-6, atol=1e-6)

    model.train()
    pred = model(x)
    loss = nn.MSELoss()(pred, y)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss in preflight")
    loss.backward()
    if x.grad is None or not torch.isfinite(x.grad).all():
        raise FloatingPointError("Invalid input gradient in preflight")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    with_grad = sum(
        p.numel() for p in model.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all()
    )
    if with_grad == 0:
        raise RuntimeError("No trainable parameter received finite gradients")
    log(
        json.dumps(
            {
                "preflight": "PASS",
                "exp_dir": str(exp_dir),
                "device": str(device),
                "trainable_parameters": n_params,
                "params_with_finite_grad": with_grad,
                "provenance": provenance,
            }
        )
    )


def source_hashes(exp_dir):
    files = {}
    for rel in [
        PROJECT / "train.py",
        PROJECT / "data_provider" / "data_loader.py",
        PROJECT / "utils" / "metrics.py",
        PROJECT / "utils" / "tools.py",
    ]:
        files[str(rel.relative_to(PROJECT))] = sha256(rel)
    for py in sorted(Path(exp_dir).rglob("*.py")):
        files[str(py.relative_to(PROJECT))] = sha256(py)
    return files


def environment_record(config, exp_dir, physical_gpu):
    return {
        "python_executable": sys.executable,
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "physical_gpu": physical_gpu,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "PID": os.getpid(),
        "precision": "float32",
        "tf32": False,
        "strict_determinism": config.strict_determinism,
        "optimizer": "Adam",
        "adam_betas": [0.9, 0.999],
        "adam_epsilon": config.adam_epsilon,
        "weight_decay": config.weight_decay,
        "grad_clip": config.grad_clip,
        "loss": "MSE in external standardized GWL space, equal weighting of 12 weeks",
        "lr_schedule": config.lr_schedule,
        "source_code_sha256": source_hashes(exp_dir),
    }


def train_model(model, data, config, checkpoint):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        eps=config.adam_epsilon,
        betas=(0.9, 0.999),
        weight_decay=config.weight_decay,
    )
    criterion = nn.MSELoss()
    train_loader = make_loader(data, "train", config.batch_size, config.workers, config.seed)
    val_loader = make_loader(data, "validation", config.batch_size, config.workers, config.seed)
    stopping = EarlyStopping(config.patience)
    metadata = data.checkpoint_metadata()
    rates = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(config.epochs):
        epoch_start = time.perf_counter()
        rate = learning_rate(epoch, config)
        rates.append(rate)
        for group in optimizer.param_groups:
            group["lr"] = rate

        model.train()
        train_sum = torch.zeros((), device="cuda", dtype=torch.float64)
        train_count = 0
        for step, (x, y, _) in enumerate(train_loader, 1):
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            if prediction.shape != y.shape:
                raise ValueError(f"Model/target shape mismatch {prediction.shape} vs {y.shape}")
            loss = criterion(prediction, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss; experiment aborted")
            loss.backward()
            if config.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            train_sum += loss.detach().double() * y.numel()
            train_count += y.numel()
            if step % 1000 == 0:
                log(
                    f"TRAIN_PROGRESS epoch={epoch + 1}/{config.epochs} "
                    f"batch={step}/{len(train_loader)} elapsed_s={time.perf_counter() - epoch_start:.2f}"
                )

        model.eval()
        val_sum = torch.zeros((), device="cuda", dtype=torch.float64)
        val_count = 0
        with torch.inference_mode():
            for x, y, _ in val_loader:
                x = x.cuda(non_blocking=True)
                y = y.cuda(non_blocking=True)
                prediction = model(x)
                val_sum += (prediction - y).square().sum(dtype=torch.float64)
                val_count += y.numel()

        train_loss = train_sum.item() / train_count
        val_loss = val_sum.item() / val_count
        if not np.isfinite([train_loss, val_loss]).all():
            raise FloatingPointError("Nonfinite epoch loss")
        assert train_count == 2642568 * 12 and val_count == 801750 * 12

        improved = stopping.update(val_loss, epoch + 1)
        if improved:
            temporary = checkpoint.with_suffix(".pending")
            try:
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_config": vars(config),
                        "best_epoch": epoch + 1,
                        "best_validation_mse": val_loss,
                        "well_id_mapping": data.ids,
                        "data_metadata": metadata,
                    },
                    temporary,
                )
                temporary.replace(checkpoint)
            finally:
                temporary.unlink(missing_ok=True)

        log(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "training_MSE": train_loss,
                    "validation_MSE": val_loss,
                    "learning_rate": rate,
                    "best_epoch": stopping.epoch,
                    "best_validation_MSE": stopping.best,
                    "saved_best_checkpoint": improved,
                    "early_stopping_stale": stopping.stale,
                    "early_stopping_patience": stopping.patience,
                    "epoch_seconds": time.perf_counter() - epoch_start,
                }
            )
        )
        if stopping.stopped:
            log(f"EARLY_STOPPING triggered: {stopping.stale} consecutive epochs without validation improvement")
            break

    log(
        json.dumps(
            {
                "status": "TRAINING_COMPLETE",
                "epochs_run": epoch + 1,
                "best_epoch": stopping.epoch,
                "best_validation_MSE": stopping.best,
                "early_stopping_triggered": stopping.stopped,
                "training_seconds": time.perf_counter() - started,
                "minimum_executed_learning_rate": min(rates),
                "peak_training_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_training_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                "peak_parent_process_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "checkpoint_sha256": sha256(checkpoint),
            }
        )
    )


def load_best(model, checkpoint, data):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["data_metadata"]["audit"]["input_sha256"] != data.digest:
        raise ValueError("Checkpoint/raw dataset digest mismatch")
    if saved["well_id_mapping"] != data.ids:
        raise ValueError("Checkpoint/well-ID mapping mismatch")
    np.testing.assert_array_equal(saved["data_metadata"]["scaler_mean"].numpy(), data.mean)
    np.testing.assert_array_equal(saved["data_metadata"]["scaler_std"].numpy(), data.scale)
    for split, origins in data.origins.items():
        np.testing.assert_array_equal(saved["data_metadata"]["forecast_origins"][split].numpy(), origins)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    log(
        f"LOAD_BEST epoch={saved['best_epoch']} validation_MSE={saved['best_validation_mse']:.12g} "
        f"sha256={sha256(checkpoint)}"
    )
    return saved


def main():
    config = parse_args()
    require_environment()
    started = time.perf_counter()
    exp_dir = (PROJECT / config.exp_dir).resolve() if not Path(config.exp_dir).is_absolute() else Path(config.exp_dir).resolve()
    checkpoint = (
        Path(config.checkpoint).resolve()
        if config.checkpoint
        else exp_dir / "checkpoints" / f"{config.pred_len}.checkpoint"
    )

    if config.check_only:
        if config.check_device == "cuda":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(config.check_gpu)
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA preflight required; no CPU fallback")
        data = GroundwaterData(log)
        log(json.dumps(data.audit))
        preflight(config, exp_dir, data, torch.device(config.check_device), config.check_batch_size)
        log("PREFLIGHT_ALL_CHECKS_PASS")
        return

    lock_file = Path(config.lock_file).resolve() if config.lock_file else exp_dir / "model.py"
    lock = model_lock(lock_file)
    reservation = None
    try:
        log(f"EXPERIMENT_SUBMITTED exp={exp_dir.name} pid={os.getpid()}")
        log(json.dumps({"config": vars(config), "exp_dir": str(exp_dir), "checkpoint": str(checkpoint)}))
        data = GroundwaterData(log)
        log(json.dumps(data.audit))
        candidates = [int(c) for c in config.gpu_candidates.split(",") if c.strip()]
        reservation, gpu_card = wait_for_gpu(candidates, log)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable after GPU reservation")

        device = torch.device("cuda")
        preflight(config, exp_dir, data, device, batch_size=config.check_batch_size)
        seed_all(config.seed, strict=config.strict_determinism)
        model, provenance = load_experiment_model(exp_dir, config)
        model = model.to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(json.dumps({"trainable_parameters": n_params, "provenance": provenance}))
        log(json.dumps(environment_record(config, exp_dir, gpu_card)))

        if not config.evaluate_only:
            train_model(model, data, config, checkpoint)
        load_best(model, checkpoint, data)

        summary = {
            "status": "EXPERIMENT_COMPLETE",
            "experiment": exp_dir.name,
            "trainable_parameters": n_params,
            "eval_split": config.eval_split,
        }
        if config.eval_split in ("val", "both"):
            val_agg = evaluate_split(model, data, "validation", config.batch_size, device, log)
            summary["val_median_joint12_NSE"] = val_agg[("joint", 12, "Median")][0]
            summary["val_mean_joint12_NSE"] = val_agg[("joint", 12, "Mean")][0]
            summary["val_median_lead12_NSE"] = val_agg[("lead", 12, "Median")][0]
            summary["val_mean_lead12_NSE"] = val_agg[("lead", 12, "Mean")][0]
        if config.eval_split in ("test", "both"):
            test_agg = evaluate_split(model, data, "test", config.batch_size, device, log)
            summary["test_median_joint12_NSE"] = test_agg[("joint", 12, "Median")][0]
            summary["test_mean_joint12_NSE"] = test_agg[("joint", 12, "Mean")][0]
            summary["test_median_lead12_NSE"] = test_agg[("lead", 12, "Median")][0]
            summary["test_mean_lead12_NSE"] = test_agg[("lead", 12, "Mean")][0]
        summary["total_wall_seconds"] = time.perf_counter() - started
        summary["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        log(json.dumps(summary))
    except Exception:
        log("EXPERIMENT_ERROR (full traceback follows)")
        traceback.print_exc()
        sys.exit(1)
    finally:
        if reservation is not None:
            reservation.close()
        lock.close()


if __name__ == "__main__":
    main()
