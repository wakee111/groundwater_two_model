"""One model registry, deterministic initialization, logging and early stopping."""
from datetime import datetime, timezone
import hashlib
import importlib
import math
import random

import numpy as np
import torch

MODEL_NAMES = ("Persistence", "GlobalLSTM", "GRU_OHE", "NHITS", "PatchTST", "iTransformer", "XLinear", "ModernTCN", "HydroLSTM")


def log(message):
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"{stamp} {message}", flush=True)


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


def build_model(config):
    if config.model not in MODEL_NAMES:
        raise ValueError(config.model)
    module = importlib.import_module("baseline.models."+config.model)
    return getattr(module, config.model)(config), module.PROVENANCE


def learning_rate(epoch, config):
    if config.model != "GlobalLSTM" or epoch < 3:
        return config.learning_rate
    # Epochs are zero-based. At epoch 3 the cosine starts at the initial LR.
    return config.minimum_lr+(config.learning_rate-config.minimum_lr)*.5*(1+math.cos(math.pi*(epoch-3)/(config.epochs-3)))


class EarlyStopping:
    def __init__(self, patience):
        self.patience, self.stale, self.best, self.epoch = patience, 0, float("inf"), None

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
