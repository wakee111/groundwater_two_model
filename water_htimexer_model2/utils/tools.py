"""Shared utilities: environment check, GPU reservation, dynamic model loading, seeding, scheduling, logging."""
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

import numpy as np
import torch


def log(message):
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"{stamp} {message}", flush=True)


def require_environment():
    if Path(sys.prefix).name != "groundwater_huaji":
        raise RuntimeError(f"groundwater_huaji required, got {sys.prefix}")


def seed_all(seed=2024, strict=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=not strict)


def learning_rate(epoch, config):
    if config.lr_schedule == "constant":
        return config.learning_rate
    if config.lr_schedule == "global_lstm":
        if epoch < 3:
            return config.learning_rate
        denom = max(config.epochs - 3, 1)
        return config.minimum_lr + (config.learning_rate - config.minimum_lr) * 0.5 * (
            1.0 + math.cos(math.pi * (epoch - 3) / denom)
        )
    if config.lr_schedule == "cosine":
        denom = max(config.epochs, 1)
        return config.minimum_lr + (config.learning_rate - config.minimum_lr) * 0.5 * (
            1.0 + math.cos(math.pi * epoch / denom)
        )
    raise ValueError(f"Unsupported lr_schedule: {config.lr_schedule}")


class EarlyStopping:
    def __init__(self, patience):
        self.patience = patience
        self.stale = 0
        self.best = float("inf")
        self.epoch = None

    def update(self, loss, epoch):
        improved = loss < self.best
        if improved:
            self.best, self.stale, self.epoch = loss, 0, epoch
        else:
            self.stale += 1
        return improved

    @property
    def stopped(self):
        return self.stale >= self.patience


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_experiment_model(exp_dir, config):
    """Load model.py from exp_dir (or final models/<name>.py) with isolated local layers/ import."""
    exp_path = Path(exp_dir).resolve()
    model_file = exp_path / "model.py"
    if not model_file.is_file():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    # Isolate local `layers` package for this experiment directory.
    for key in list(sys.modules):
        if key == "layers" or key.startswith("layers."):
            del sys.modules[key]

    exp_str = str(exp_path)
    inserted = False
    if exp_str not in sys.path:
        sys.path.insert(0, exp_str)
        inserted = True
    try:
        spec = importlib.util.spec_from_file_location(f"exp_model_{exp_path.name}", model_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load spec from {model_file}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if inserted and exp_str in sys.path:
            sys.path.remove(exp_str)

    if hasattr(module, "build_model"):
        model = module.build_model(config)
    elif hasattr(module, "Model"):
        model = module.Model(config)
    else:
        raise AttributeError(f"{model_file} must define build_model(config) or Model(config)")

    provenance = getattr(module, "PROVENANCE", {"experiment": exp_path.name, "file": str(model_file)})
    return model, provenance


def model_lock(lock_target):
    stream = open(lock_target, "r")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise RuntimeError(f"Duplicate submission already running/waiting: {lock_target}") from None
    return stream


def gpu_inventory():
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    active = {}
    for line in apps.stdout.strip().splitlines():
        fields = [s.strip() for s in line.split(",")]
        if len(fields) == 2 and fields[1].isdigit():
            active.setdefault(fields[0], []).append(int(fields[1]))
    cards = []
    for line in query.stdout.strip().splitlines():
        index, uuid, name, utilization, free = [s.strip() for s in line.split(",")]
        cards.append(
            {
                "index": int(index),
                "uuid": uuid,
                "name": name,
                "utilization_percent": int(utilization),
                "free_MiB": int(free),
                "compute_PIDs": active.get(uuid, []),
            }
        )
    return cards


def wait_for_gpu(candidates, logger, stable_seconds=10):
    """Reserve one idle physical GPU using an OS-managed abstract UNIX socket."""
    stable_since = {}
    last_status = 0.0
    logger(f"QUEUED pid={os.getpid()} waiting for idle GPU in {candidates}; no training started")
    while True:
        now = time.monotonic()
        try:
            inventory = gpu_inventory()
            for card in inventory:
                index = card["index"]
                if index not in candidates:
                    continue
                idle = (
                    not card["compute_PIDs"]
                    and card["utilization_percent"] <= 10
                    and card["free_MiB"] >= 8192
                )
                if not idle:
                    stable_since.pop(index, None)
                    continue
                stable_since.setdefault(index, now)
                if now - stable_since[index] < stable_seconds:
                    continue
                reservation = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    reservation.bind("\0gems-ger-baselines:" + card["uuid"])
                except OSError:
                    reservation.close()
                    continue
                fresh = next(g for g in gpu_inventory() if g["uuid"] == card["uuid"])
                if fresh["compute_PIDs"] or fresh["utilization_percent"] > 10:
                    reservation.close()
                    stable_since.pop(index, None)
                    continue
                os.environ["CUDA_VISIBLE_DEVICES"] = card["uuid"]
                os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                logger(
                    f"GPU_GRANTED pid={os.getpid()} physical_index={index} "
                    f"uuid={card['uuid']} CUDA_VISIBLE_DEVICES={card['uuid']}"
                )
                return reservation, card
            if now - last_status >= 60:
                logger(f"WAITING_FOR_GPU pid={os.getpid()} inventory={inventory}")
                last_status = now
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            logger(f"GPU_QUERY_RETRY {type(error).__name__}: {error}")
        time.sleep(5)
