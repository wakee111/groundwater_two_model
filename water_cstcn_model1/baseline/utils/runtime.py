"""Durable resource waiting and duplicate protection without extra state files."""
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def require_environment():
    if Path(sys.prefix).name != "groundwater_huaji":
        raise RuntimeError(f"groundwater_huaji required, got {sys.prefix}")


def model_lock(script):
    stream = open(script, "r")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise RuntimeError(f"Duplicate submission already running/waiting: {script}") from None
    return stream


def gpu_inventory():
    query = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.free",
        "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=15)
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=15)
    active = {}
    for line in apps.stdout.strip().splitlines():
        fields = [s.strip() for s in line.split(",")]
        if len(fields) == 2 and fields[1].isdigit():
            active.setdefault(fields[0], []).append(int(fields[1]))
    cards = []
    for line in query.stdout.strip().splitlines():
        index, uuid, name, utilization, free = [s.strip() for s in line.split(",")]
        cards.append({"index": int(index), "uuid": uuid, "name": name,
                      "utilization_percent": int(utilization), "free_MiB": int(free),
                      "compute_PIDs": active.get(uuid, [])})
    return cards


def wait_for_gpu(candidates, logger, stable_seconds=30):
    """Reserve one idle physical GPU with an OS-managed abstract socket.

    All independently nohup-submitted models share these reservation names,
    so at most one of our experiments trains on each GPU. No lock/PID files
    are generated. Other users' compute processes must have exited before
    the 30-second idle interval; their processes are never stopped or changed.
    """
    stable_since = {}
    last_status = 0.
    logger(f"QUEUED pid={os.getpid()} waiting for idle GPU in {candidates}; no training started")
    while True:
        now = time.monotonic()
        try:
            inventory = gpu_inventory()
            for card in inventory:
                index = card["index"]
                if index not in candidates:
                    continue
                idle = not card["compute_PIDs"] and card["utilization_percent"] <= 10 and card["free_MiB"] >= 8192
                if not idle:
                    stable_since.pop(index, None)
                    continue
                stable_since.setdefault(index, now)
                if now-stable_since[index] < stable_seconds:
                    continue
                reservation = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    reservation.bind("\0gems-ger-baselines:"+card["uuid"])
                except OSError:
                    reservation.close()
                    continue
                # Recheck after reservation to narrow the race with external launchers.
                fresh = next(g for g in gpu_inventory() if g["uuid"] == card["uuid"])
                if fresh["compute_PIDs"] or fresh["utilization_percent"] > 10:
                    reservation.close()
                    stable_since.pop(index, None)
                    continue
                os.environ["CUDA_VISIBLE_DEVICES"] = card["uuid"]
                os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                logger(f"GPU_GRANTED pid={os.getpid()} physical_index={index} uuid={card['uuid']} CUDA_VISIBLE_DEVICES={card['uuid']}")
                return reservation, card
            if now-last_status >= 60:
                logger(f"WAITING_FOR_GPU pid={os.getpid()} inventory={inventory}")
                last_status = now
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            logger(f"GPU_QUERY_RETRY {type(error).__name__}: {error}")
        time.sleep(10)
