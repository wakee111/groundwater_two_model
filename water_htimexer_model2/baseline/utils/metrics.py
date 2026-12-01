"""Original-unit per-well NSE, MAE, RMSE, and squared Pearson correlation."""
import numpy as np

SCOPES = [("joint", h) for h in [1, 4, 8, 12]]+[("lead", h) for h in range(1, 13)]
METRICS = ("NSE", "MAE", "RMSE", "R2")


def score_pair(truth, prediction):
    y, p = np.asarray(truth, dtype=np.float64).ravel(), np.asarray(prediction, dtype=np.float64).ravel()
    if y.shape != p.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise FloatingPointError("Invalid shape or nonfinite evaluation values; failed wells are not dropped")
    error = p-y
    yc, pc = y-y.mean(), p-p.mean()
    yvar = np.dot(yc, yc)
    pvar = np.dot(pc, pc)
    constant_y, constant_p = y.max() == y.min(), p.max() == p.min()
    sse = np.dot(error, error)
    nse = np.nan if constant_y or yvar == 0 else 1.-sse/yvar
    r2 = np.nan if constant_y or constant_p or yvar == 0 or pvar == 0 else np.clip(np.dot(yc, pc)**2/(yvar*pvar), 0., 1.)
    return np.array([nse, np.abs(error).mean(), np.sqrt(sse/len(y)), r2])


def scores_for_well(truth, prediction):
    if np.shape(truth) != (510, 12) or np.shape(prediction) != (510, 12):
        raise ValueError("Each test well must have exactly 510 origins and 12 direct leads")
    return np.stack([score_pair(truth[:, :h], prediction[:, :h]) if kind == "joint"
                     else score_pair(truth[:, h-1], prediction[:, h-1]) for kind, h in SCOPES])


def print_tables(per_well, logger, aggregations=("Min", "Mean", "Median", "Max")):
    if per_well.shape != (3207, 16, 4):
        raise ValueError("Require all 3207 wells, 16 scopes and four metrics")
    logger("Aggregation: equal-weight per-well scores; no pooling across wells, no negative-NSE clipping, no origin/lead de-duplication. R2 is squared Pearson correlation.")
    functions = {"Min": np.nanmin, "Mean": np.nanmean, "Median": np.nanmedian, "Max": np.nanmax}
    aggregate = {}
    for kind, title in [("joint", "Joint Horizon Evaluation"), ("lead", "Individual Lead-Time Evaluation")]:
        indices = [i for i, scope in enumerate(SCOPES) if scope[0] == kind]
        for aggregation in aggregations:
            logger(f"\n{title} ({aggregation})")
            logger(f"{'Horizon' if kind == 'joint' else 'Lead':<10} {'NSE':>13} {'MAE':>13} {'RMSE':>13} {'R2':>13}")
            for i in indices:
                values = per_well[:, i, :]
                function = functions[aggregation]
                row = [float(function(values[:, j])) if np.isfinite(values[:, j]).any() else np.nan for j in range(4)]
                logger(f"{SCOPES[i][1]:<10}"+''.join(f"{v:>14.8f}" for v in row))
                aggregate[(kind, SCOPES[i][1], aggregation)] = row
        logger(f"\n{title} (Valid Wells)")
        logger(f"{'Horizon' if kind == 'joint' else 'Lead':<10} {'NSE':>13} {'MAE':>13} {'RMSE':>13} {'R2':>13}")
        for i in indices:
            counts = np.isfinite(per_well[:, i, :]).sum(axis=0)
            logger(f"{SCOPES[i][1]:<10}"+''.join(f"{v:>14d}" for v in counts))
    return aggregate


def check_metric_definitions():
    y = np.array([1., 2., 3., 4.])
    np.testing.assert_allclose(score_pair(y, y), [1., 0., 0., 1.])
    np.testing.assert_allclose(score_pair(y, y+1), [.2, 1., 1., 1.])
    np.testing.assert_allclose(score_pair(y, y.mean()+np.zeros(4))[:3], [0., 1., np.sqrt(1.25)])
    assert np.isnan(score_pair(y, np.ones(4))[3])
    assert np.isnan(score_pair(np.ones(4), np.arange(4.))[[0, 3]]).all()
    assert score_pair(y, -100*y)[0] < 0
    try:
        score_pair(y, np.array([1., 2., np.inf, 4.]))
    except FloatingPointError:
        pass
    else:
        raise AssertionError("Nonfinite predictions must fail explicitly")
    truth = np.arange(6120.).reshape(510, 12)
    pred = truth+np.arange(12)[None, :]
    all_scores = scores_for_well(truth, pred)
    np.testing.assert_array_equal(all_scores[3], score_pair(truth.ravel(), pred.ravel()))
    np.testing.assert_array_equal(all_scores[-1], score_pair(truth[:, 11], pred[:, 11]))
    assert all_scores[3, 0] != np.mean(all_scores[4:, 0])
