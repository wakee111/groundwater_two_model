"""Memory-only, original-unit evaluation using exactly the common test origins."""
import time
import numpy as np
import torch

from baseline.data_provider.data_loader import WindowDataset
from baseline.utils.metrics import scores_for_well, print_tables


def evaluate(model, data, config, logger, aggregations=("Min", "Mean", "Median", "Max")):
    started = time.perf_counter()
    model.eval()
    device = torch.device("cpu" if config.model == "Persistence" else "cuda")
    dataset = WindowDataset(data, "test")
    origins = dataset.origins
    results = np.empty((3207, 16, 4), dtype=np.float64)
    with torch.inference_mode():
        for well in range(3207):
            truth = data.gwl[well, origins[:, None]+np.arange(1, 13)[None, :]]
            if config.model == "Persistence":
                # Exact definition in original units; avoid float32 inverse-transform roundoff.
                prediction = np.repeat(data.gwl[well, origins, None], 12, axis=1)
            else:
                prediction = np.empty((510, 12), dtype=np.float64)
                for first in range(0, 510, config.batch_size):
                    end = min(first+config.batch_size, 510)
                    indices = well*510+np.arange(first, end)
                    x, _, metadata = dataset[indices]
                    out = model(x.to(device), metadata[:, 0].to(device))
                    if out.shape != (end-first, 12, 1) or not torch.isfinite(out).all():
                        raise FloatingPointError(f"Invalid prediction at well {data.ids[well]}")
                    prediction[first:end] = out[:, :, 0].cpu().numpy().astype(np.float64)*data.scale[well, -1]+data.mean[well, -1]
            results[well] = scores_for_well(truth, prediction)
            if (well+1) % 500 == 0:
                logger(f"Test evaluation progress: {well+1}/3207 wells, elapsed_s={time.perf_counter()-started:.2f}")
    logger(f"TEST_EVALUATION_COMPLETE wells=3207 origins_per_well=510 target_pairs={3207*510*12} seconds={time.perf_counter()-started:.3f}")
    return print_tables(results, logger, aggregations=aggregations)
