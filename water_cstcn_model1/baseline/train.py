"""One fresh GEMS-GER protocol for seven global baseline models.

Official runs are submitted through each model's scripts/12.sh. All output is
stdout/stderr for the caller's single model log; no result/config files exist.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))

import numpy as np
import torch
from torch import nn

from baseline.data_provider.data_loader import GroundwaterData, make_loader
from baseline.utils.evaluation import evaluate
from baseline.utils.runtime import require_environment, model_lock, wait_for_gpu
from baseline.utils.tools import MODEL_NAMES, build_model, seed_all, learning_rate, EarlyStopping, log, sha256
from baseline.utils.verify import preflight

MODEL_DEFAULTS = {
    "Persistence": {},
    "GlobalLSTM": {"hidden_size": 128, "dropout": .3},
    "GRU_OHE": {"hidden_size": 100, "dropout": .2},
    "NHITS": {"dropout": 0., "mlp_width": 512},
    "PatchTST": {"d_model": 128, "d_ff": 256, "e_layers": 3, "dropout": .2},
    "iTransformer": {"d_model": 128, "d_ff": 128, "e_layers": 2, "dropout": .1},
    "XLinear": {"d_model": 512, "head_dropout": .2},
    "ModernTCN": {"d_model": 64, "e_layers": 1, "dropout": .2, "head_dropout": 0.},
    "HydroLSTM": {"hidden_size": 128, "dropout": .2},
}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODEL_NAMES, default="GlobalLSTM")
    p.add_argument("--seq-len", type=int, choices=[52], default=52)
    p.add_argument("--pred-len", type=int, choices=[12], default=12)
    p.add_argument("--enc-in", type=int, choices=[16], default=16)
    p.add_argument("--c-out", type=int, choices=[1], default=1)
    p.add_argument("--target", choices=["GWL"], default="GWL")
    p.add_argument("--seed", type=int, choices=[2024], default=2024)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=.001)
    p.add_argument("--minimum-lr", type=float, default=0.)
    p.add_argument("--adam-epsilon", type=float, choices=[1e-4], default=1e-4)
    p.add_argument("--hidden-size", type=int)
    p.add_argument("--num-layers", type=int, choices=[1], default=1)
    p.add_argument("--dropout", type=float)
    p.add_argument("--d-model", type=int)
    p.add_argument("--d-ff", type=int)
    p.add_argument("--e-layers", type=int)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--patch-len", type=int, default=16)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--mlp-width", type=int)
    p.add_argument("--pool-kernels", type=int, nargs=3, default=[2, 2, 1])
    p.add_argument("--freq-downsample", type=int, nargs=3, default=[4, 2, 1])
    p.add_argument("--t-ff", type=int, default=128)
    p.add_argument("--c-ff", type=int, default=16)
    p.add_argument("--head-dropout", type=float)
    p.add_argument("--embed-dropout", type=float, default=0.)
    p.add_argument("--t-dropout", type=float, default=0.)
    p.add_argument("--c-dropout", type=float, default=0.)
    p.add_argument("--patch-size", type=int, default=4)
    p.add_argument("--patch-stride", type=int, default=2)
    p.add_argument("--ffn-ratio", type=int, default=8)
    p.add_argument("--large-size", type=int, default=15)
    p.add_argument("--small-size", type=int, default=5)
    p.add_argument("--lag", type=int, default=13)
    p.add_argument("--gpu-candidates", default="0,1")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--check-all", action="store_true")
    p.add_argument("--check-device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--check-gpu", type=int, default=0)
    p.add_argument("--check-batch-size", type=int, default=8)
    p.add_argument("--evaluate-only", action="store_true")
    args = p.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.check_batch_size) < 1 or args.workers < 0:
        p.error("positive epochs/patience/batch sizes and nonnegative workers required")
    if not 0 <= args.minimum_lr <= args.learning_rate or args.learning_rate <= 0:
        p.error("require 0 <= minimum-lr <= positive learning-rate")
    return args


def model_config(args, model=None):
    c = deepcopy(args)
    c.model = model or args.model
    defaults = {"hidden_size": 128, "dropout": .1, "d_model": 128, "d_ff": 256,
                "e_layers": 2, "mlp_width": 512, "head_dropout": 0.}
    defaults.update(MODEL_DEFAULTS[c.model])
    for key, value in defaults.items():
        if getattr(c, key) is None:
            setattr(c, key, value)
    c.n_wells = 3207
    c.task_name = "long_term_forecast"
    c.factor = 3
    c.activation = "gelu"
    c.embed, c.freq = "timeF", "w"
    c.features, c.usenorm = "MS", True
    if c.model == "GlobalLSTM" and (c.hidden_size != 128 or c.dropout != .3 or c.num_layers != 1):
        raise ValueError("GlobalLSTM architecture is fixed to 128 units, one layer, dropout 0.3")
    return c


def environment_record(config, physical_gpu):
    gpu = None if config.model == "Persistence" else torch.cuda.get_device_name(0)
    return {"python_executable": sys.executable, "python": sys.version, "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__, "gpu": gpu, "physical_gpu": physical_gpu,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "PID": os.getpid(), "PPID": os.getppid(), "SID": os.getsid(0),
        "precision": "float32", "deterministic_algorithms": True,
        "determinism_mode": "strict" if config.model == "GlobalLSTM" else "warn-only for unsupported model-specific CUDA operators",
        "tf32": False, "optimizer": "Adam", "adam_betas": [.9, .999], "adam_epsilon": config.adam_epsilon,
        "loss": "MSE in external standardized GWL space, equal weighting of 12 weeks",
        "learning_rate_schedule": {"kind": "three initial epochs then epoch-wise cosine" if config.model == "GlobalLSTM" else "constant",
                                   "initial_lr": config.learning_rate, "eta_min": config.minimum_lr,
                                   "warmup_epochs_at_initial_lr": 3 if config.model == "GlobalLSTM" else 0,
                                   "cosine_T_max": max(config.epochs-3, 0) if config.model == "GlobalLSTM" else None},
        "source_code_sha256": {str(p.relative_to(BASE)): sha256(p) for p in sorted(BASE.rglob("*.py"))}}


def train_model(model, data, config, checkpoint):
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                 eps=config.adam_epsilon, betas=(.9, .999))
    criterion = nn.MSELoss()
    train = make_loader(data, "train", config.batch_size, config.workers, config.seed)
    validation = make_loader(data, "validation", config.batch_size, config.workers, config.seed)
    stopping = EarlyStopping(config.patience)
    metadata = data.checkpoint_metadata()
    rates = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(config.epochs):
        epoch_start = time.perf_counter()
        rate = learning_rate(epoch, config)
        rates.append(rate)
        for group in optimizer.param_groups:
            group["lr"] = rate
        model.train()
        train_sum = torch.zeros((), device="cuda", dtype=torch.float64)
        train_count = 0
        for step, (x, y, info) in enumerate(train, 1):
            x, y, ids = x.cuda(non_blocking=True), y.cuda(non_blocking=True), info[:, 0].cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, ids)
            if prediction.shape != y.shape:
                raise ValueError(f"Model/target shape mismatch {prediction.shape} {y.shape}")
            loss = criterion(prediction, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss; experiment aborted, no failed wells dropped")
            loss.backward()
            optimizer.step()
            train_sum += loss.detach().double()*y.numel()
            train_count += y.numel()
            if step % 500 == 0:
                log(f"TRAIN_PROGRESS epoch={epoch+1}/{config.epochs} batch={step}/{len(train)} elapsed_s={time.perf_counter()-epoch_start:.3f}")
        model.eval()
        validation_sum = torch.zeros((), device="cuda", dtype=torch.float64)
        validation_count = 0
        with torch.inference_mode():
            for x, y, info in validation:
                x, y, ids = x.cuda(non_blocking=True), y.cuda(non_blocking=True), info[:, 0].cuda(non_blocking=True)
                prediction = model(x, ids)
                validation_sum += (prediction-y).square().sum(dtype=torch.float64)
                validation_count += y.numel()
        train_loss = train_sum.item()/train_count
        validation_loss = validation_sum.item()/validation_count
        if not np.isfinite([train_loss, validation_loss]).all():
            raise FloatingPointError("Nonfinite epoch loss")
        assert train_count == 2642568*12 and validation_count == 801750*12
        improved = stopping.update(validation_loss, epoch+1)
        if improved:
            temporary = checkpoint.with_suffix(".pending")
            try:
                torch.save({"model_state_dict": model.state_dict(), "model_config": vars(config),
                    "best_epoch": epoch+1, "best_validation_mse": validation_loss,
                    "well_id_mapping": data.ids, "data_metadata": metadata}, temporary)
                temporary.replace(checkpoint)
            finally:
                temporary.unlink(missing_ok=True)
        log(json.dumps({"epoch": epoch+1, "training_MSE": train_loss, "validation_MSE": validation_loss,
                        "learning_rate": rate, "best_epoch": stopping.epoch, "best_validation_MSE": stopping.best,
                        "saved_best_checkpoint": improved, "early_stopping_stale": stopping.stale,
                        "early_stopping_patience": stopping.patience, "epoch_seconds": time.perf_counter()-epoch_start}))
        if stopping.stopped:
            log(f"EARLY_STOPPING triggered: {stopping.stale} consecutive epochs without validation improvement")
            break
    log(json.dumps({"status": "TRAINING_COMPLETE", "epochs_run": epoch+1, "best_epoch": stopping.epoch,
                    "best_validation_MSE": stopping.best, "early_stopping_triggered": stopping.stopped,
                    "training_seconds": time.perf_counter()-started, "minimum_executed_learning_rate": min(rates),
                    "peak_training_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_training_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "peak_parent_process_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    "checkpoint_sha256": sha256(checkpoint)}))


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
    log(f"TEST_LOAD_BEST epoch={saved['best_epoch']} validation_MSE={saved['best_validation_mse']:.12g} sha256={sha256(checkpoint)}")
    return saved


def main():
    args = arguments()
    require_environment()
    started = time.perf_counter()
    if args.check_only or args.check_all:
        if args.check_device == "cuda":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.check_gpu)
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA preflight required; no CPU fallback")
        data = GroundwaterData(log)
        log(json.dumps(data.audit))
        names = MODEL_NAMES if args.check_all else [args.model]
        for name in names:
            config = model_config(args, name)
            preflight(config, data, torch.device(args.check_device), log, args.check_batch_size)
        log("ALL_REQUESTED_CORRECTNESS_CHECKS_PASS; smoke updates are discarded, not formal experimental results")
        return
    config = model_config(args)
    script = BASE/config.model/"scripts/12.sh"
    checkpoint = BASE/config.model/"checkpoints/12.checkpoint"
    held_model_lock = model_lock(script)
    reservation = None
    try:
        log(f"EXPERIMENT_SUBMITTED model={config.model} pid={os.getpid()} ppid={os.getppid()} sid={os.getsid(0)}")
        log(json.dumps({"config": vars(config), "weight_initialization": "random from scratch; no historical files or caches used"}))
        if config.model != "Persistence" and checkpoint.exists() and not config.evaluate_only:
            raise RuntimeError(f"Refusing to overwrite existing valid checkpoint: {checkpoint}")
        # Prepare/audit CPU data before reserving a GPU, so the idle GPU is not
        # held through CSV parsing and no external job can silently start in that gap.
        data = GroundwaterData(log)
        log(json.dumps(data.audit))
        if config.model == "Persistence":
            if config.evaluate_only:
                raise ValueError("Persistence is evaluated directly; it has no checkpoint")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            physical = None
            device = torch.device("cpu")
        else:
            candidates = [int(x) for x in config.gpu_candidates.split(",")]
            reservation, physical = wait_for_gpu(candidates, log)
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA required for formal training/evaluation; no CPU fallback")
            device = torch.device("cuda")
        if config.evaluate_only:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            config = SimpleNamespace(**saved["model_config"])
        preflight(config, data, device, log)
        # All preflight optimizer updates are discarded. Reinitialize the formal model.
        seed_all(config.seed, strict=config.model == "GlobalLSTM")
        model, provenance = build_model(config)
        model.to(device)
        log(json.dumps({"environment": environment_record(config, physical), "provenance": provenance,
                        "parameter_count": sum(p.numel() for p in model.parameters()), "full_model_config": vars(config)}))
        log("MODEL_STRUCTURE\n"+str(model))
        if config.model == "GRU_OHE":
            log(f"OHE mapping=numeric filename index; dimensions=3207; full identity gate parameters={3207*3*config.hidden_size}; fusion=input GRU gates at every historical step; no bottleneck")
        if config.model != "Persistence":
            if not config.evaluate_only:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                train_model(model, data, config, checkpoint)
            load_best(model, checkpoint, data)
        result = evaluate(model, data, config, log)
        log(json.dumps({"status": "EXPERIMENT_COMPLETE", "model": config.model,
                        "median_joint12_NSE": result[("joint", 12, "Median")][0],
                        "total_wall_seconds": time.perf_counter()-started,
                        "peak_parent_process_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None}))
    finally:
        if reservation is not None:
            reservation.close()
        held_model_lock.close()


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt):
        log("EXPERIMENT_ERROR (full traceback follows)")
        traceback.print_exc()
        sys.exit(1)
