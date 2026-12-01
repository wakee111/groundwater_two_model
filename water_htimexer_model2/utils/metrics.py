"""Original-unit per-well NSE, MAE, RMSE, squared Pearson R2, and split evaluation."""
import time
import numpy as np
import torch

from data_provider.data_loader import WindowDataset

SCOPES = [("joint", h) for h in [1, 4, 8, 12]] + [("lead", h) for h in range(1, 13)]
METRICS = ("NSE", "MAE", "RMSE", "R2")


def score_pair(truth, prediction):
    y = np.asarray(truth, dtype=np.float64).ravel()
    p = np.asarray(prediction, dtype=np.float64).ravel()
    if y.shape != p.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise FloatingPointError("Invalid shape or nonfinite evaluation values; failed wells are not dropped")
    error = p - y
    yc, pc = y - y.mean(), p - p.mean()
    yvar = np.dot(yc, yc)
    pvar = np.dot(pc, pc)
    constant_y, constant_p = y.max() == y.min(), p.max() == p.min()
    sse = np.dot(error, error)
    nse = np.nan if constant_y or yvar == 0 else 1.0 - sse / yvar
    r2 = (
        np.nan
        if constant_y or constant_p or yvar == 0 or pvar == 0
        else np.clip(np.dot(yc, pc) ** 2 / (yvar * pvar), 0.0, 1.0)
    )
    return np.array([nse, np.abs(error).mean(), np.sqrt(sse / len(y)), r2])


def scores_for_well(truth, prediction, expected_origins):
    if np.shape(truth) != (expected_origins, 12) or np.shape(prediction) != (expected_origins, 12):
        raise ValueError(f"Each well must have exactly ({expected_origins}, 12) origins and leads")
    return np.stack(
        [
            score_pair(truth[:, :h], prediction[:, :h])
            if kind == "joint"
            else score_pair(truth[:, h - 1], prediction[:, h - 1])
            for kind, h in SCOPES
        ]
    )


def print_tables(per_well, split_label, logger, aggregations=("Min", "Mean", "Median", "Max")):
    if per_well.shape != (3207, 16, 4):
        raise ValueError("Require all 3207 wells, 16 scopes and four metrics")
    logger(
        f"[{split_label}] Aggregation: equal-weight per-well scores; no pooling across wells, "
        "no negative-NSE clipping, no origin/lead de-duplication. R2 is squared Pearson correlation."
    )
    functions = {"Min": np.nanmin, "Mean": np.nanmean, "Median": np.nanmedian, "Max": np.nanmax}
    aggregate = {}
    for kind, title in [("joint", "Joint Horizon Evaluation"), ("lead", "Individual Lead-Time Evaluation")]:
        indices = [i for i, scope in enumerate(SCOPES) if scope[0] == kind]
        for aggregation in aggregations:
            logger(f"\n[{split_label}] {title} ({aggregation})")
            logger(f"{'Horizon' if kind == 'joint' else 'Lead':<10} {'NSE':>13} {'MAE':>13} {'RMSE':>13} {'R2':>13}")
            for i in indices:
                values = per_well[:, i, :]
                function = functions[aggregation]
                row = [
                    float(function(values[:, j])) if np.isfinite(values[:, j]).any() else np.nan
                    for j in range(4)
                ]
                logger(f"{SCOPES[i][1]:<10}" + "".join(f"{v:>14.8f}" for v in row))
                aggregate[(kind, SCOPES[i][1], aggregation)] = row
        logger(f"\n[{split_label}] {title} (Valid Wells)")
        logger(f"{'Horizon' if kind == 'joint' else 'Lead':<10} {'NSE':>13} {'MAE':>13} {'RMSE':>13} {'R2':>13}")
        for i in indices:
            counts = np.isfinite(per_well[:, i, :]).sum(axis=0)
            logger(f"{SCOPES[i][1]:<10}" + "".join(f"{v:>14d}" for v in counts))
    return aggregate


def evaluate_split(model, data, split, batch_size, device, logger, aggregations=("Min", "Mean", "Median", "Max")):
    started = time.perf_counter()
    model.eval()
    dataset = WindowDataset(data, split)
    origins = dataset.origins
    n_origins = len(origins)
    results = np.empty((3207, 16, 4), dtype=np.float64)
    split_label = split.upper()
    with torch.inference_mode():
        for well in range(3207):
            truth = data.gwl[well, origins[:, None] + np.arange(1, 13)[None, :]]
            prediction = np.empty((n_origins, 12), dtype=np.float64)
            for first in range(0, n_origins, batch_size):
                end = min(first + batch_size, n_origins)
                indices = well * n_origins + np.arange(first, end)
                x, _, _ = dataset[indices]
                out = model(x.to(device))
                if out.shape != (end - first, 12, 1) or not torch.isfinite(out).all():
                    raise FloatingPointError(f"Invalid prediction at well {data.ids[well]} ({split})")
                prediction[first:end] = (
                    out[:, :, 0].cpu().numpy().astype(np.float64) * data.scale[well, -1]
                    + data.mean[well, -1]
                )
            results[well] = scores_for_well(truth, prediction, n_origins)
            if (well + 1) % 500 == 0:
                logger(
                    f"{split_label} evaluation progress: {well + 1}/3207 wells, "
                    f"elapsed_s={time.perf_counter() - started:.2f}"
                )
    logger(
        f"{split_label}_EVALUATION_COMPLETE wells=3207 origins_per_well={n_origins} "
        f"target_pairs={3207 * n_origins * 12} seconds={time.perf_counter() - started:.3f}"
    )
    return print_tables(results, split_label, logger, aggregations=aggregations)


def check_metric_definitions():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(score_pair(y, y), [1.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(score_pair(y, y + 1), [0.2, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(score_pair(y, y.mean() + np.zeros(4))[:3], [0.0, 1.0, np.sqrt(1.25)])
    assert np.isnan(score_pair(y, np.ones(4))[3])
    assert np.isnan(score_pair(np.ones(4), np.arange(4.0))[[0, 3]]).all()
    assert score_pair(y, -100 * y)[0] < 0
    try:
        score_pair(y, np.array([1.0, 2.0, np.inf, 4.0]))
    except FloatingPointError:
        pass
    else:
        raise AssertionError("Nonfinite predictions must fail explicitly")
    truth = np.arange(6120.0).reshape(510, 12)
    pred = truth + np.arange(12)[None, :]
    all_scores = scores_for_well(truth, pred, 510)
    np.testing.assert_array_equal(all_scores[3], score_pair(truth.ravel(), pred.ravel()))
    np.testing.assert_array_equal(all_scores[-1], score_pair(truth[:, 11], pred[:, 11]))
    assert all_scores[3, 0] != np.mean(all_scores[4:, 0])
