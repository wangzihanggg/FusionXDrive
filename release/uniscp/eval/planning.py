import math

import numpy as np

DEFAULT_THRESHOLDS = {
    "lateral_accel": 4.89,
    "longitudinal_jerk": 4.13,
    "curvature": 0.20,
}

RESAMPLE_HZ = 10.0


def _natural_cubic_spline(times, values, grid):
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    n = len(times)
    if n < 3:
        return np.interp(grid, times, values)
    h = np.diff(times)
    interior = n - 2
    lower = np.zeros(interior)
    diag = np.zeros(interior)
    upper = np.zeros(interior)
    rhs = np.zeros(interior)
    for index in range(interior):
        diag[index] = 2.0 * (h[index] + h[index + 1])
        rhs[index] = 6.0 * ((values[index + 2] - values[index + 1]) / h[index + 1]
                            - (values[index + 1] - values[index]) / h[index])
        if index > 0:
            lower[index] = h[index]
        if index < interior - 1:
            upper[index] = h[index + 1]
    for index in range(1, interior):
        factor = lower[index] / diag[index - 1]
        diag[index] -= factor * upper[index - 1]
        rhs[index] -= factor * rhs[index - 1]
    second = np.zeros(n)
    second[-2] = rhs[-1] / diag[-1]
    for index in range(interior - 2, -1, -1):
        second[index + 1] = (rhs[index] - upper[index] * second[index + 2]) / diag[index]

    grid = np.asarray(grid, dtype=float)
    interval = np.clip(np.searchsorted(times, grid) - 1, 0, n - 2)
    span = h[interval]
    left = times[interval + 1] - grid
    right = grid - times[interval]
    return (second[interval] * left ** 3 / (6.0 * span)
            + second[interval + 1] * right ** 3 / (6.0 * span)
            + (values[interval] - second[interval] * span ** 2 / 6.0) * left / span
            + (values[interval + 1] - second[interval + 1] * span ** 2 / 6.0) * right / span)


def ade(prediction, target):
    pred = np.asarray(prediction, dtype=float)
    gt = np.asarray(target, dtype=float)
    if pred.shape != gt.shape:
        raise ValueError("prediction and target must share shape")
    return float(np.mean(np.linalg.norm(pred - gt, axis=-1)))


def fde(prediction, target):
    pred = np.asarray(prediction, dtype=float)
    gt = np.asarray(target, dtype=float)
    return float(np.linalg.norm(pred[-1] - gt[-1]))


def min_ade(predictions, target):
    return min(ade(mode, target) for mode in predictions)


def min_fde(predictions, target):
    return min(fde(mode, target) for mode in predictions)


def weighted_ade(prediction, target, weights=None):
    pred = np.asarray(prediction, dtype=float)
    gt = np.asarray(target, dtype=float)
    errors = np.linalg.norm(pred - gt, axis=-1)
    if weights is None:
        weights = np.arange(1, len(errors) + 1, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != errors.shape:
        raise ValueError("weights must match number of waypoints")
    return float(np.sum(weights * errors) / np.sum(weights))


def l2_at(prediction, target, seconds, dt=0.5):
    index = int(round(seconds / dt)) - 1
    if index < 0 or index >= len(target):
        raise ValueError("requested time is outside the prediction horizon")
    pred = np.asarray(prediction, dtype=float)
    gt = np.asarray(target, dtype=float)
    return float(np.linalg.norm(pred[index] - gt[index]))


def comfort(prediction, dt=None, thresholds=None, spacing=0.5, hz=None):
    thresholds = dict(DEFAULT_THRESHOLDS, **(thresholds or {}))
    dt = dt if dt is not None else 1.0 / (hz or RESAMPLE_HZ)
    prediction = np.asarray(prediction, dtype=float)
    knots = np.arange(1, len(prediction) + 1, dtype=float) * spacing
    knots = np.concatenate([[0.0], knots])
    values = np.vstack([np.zeros((1, 2)), prediction])
    grid = np.arange(0.0, knots[-1] + 1e-9, dt)
    points = np.stack([_natural_cubic_spline(knots, values[:, 0], grid),
                       _natural_cubic_spline(knots, values[:, 1], grid)], axis=1)
    velocity = np.diff(points, axis=0) / dt
    speed = np.linalg.norm(velocity, axis=1)
    heading = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
    yaw_rate = np.diff(heading) / dt
    lateral_accel = speed[1:] * yaw_rate
    longitudinal_accel = np.diff(speed) / dt
    jerk = np.diff(longitudinal_accel) / dt
    safe_speed = np.where(speed[1:] < 1e-6, 1e-6, speed[1:])
    curvature = yaw_rate / safe_speed

    compliant = []
    for index in range(len(points) - 1):
        lateral = abs(lateral_accel[index - 1]) if index >= 1 else 0.0
        jerk_value = abs(jerk[index - 2]) if index >= 2 else 0.0
        curve_value = abs(curvature[index - 1]) if index >= 1 else 0.0
        compliant.append(
            lateral <= thresholds["lateral_accel"]
            and jerk_value <= thresholds["longitudinal_jerk"]
            and curve_value <= thresholds["curvature"]
        )
    return {
        "score": sum(1 for flag in compliant if flag) / len(compliant) if compliant else 0.0,
        "lateral_accel_max": float(np.max(np.abs(lateral_accel))) if lateral_accel.size else 0.0,
        "jerk_max": float(np.max(np.abs(jerk))) if jerk.size else 0.0,
        "curvature_max": float(np.max(np.abs(curvature))) if curvature.size else 0.0,
    }


def ade_at_tau(errors, scores, tau):
    paired = [(error, score) for error, score in zip(errors, scores) if score is not None and score >= tau]
    if not paired:
        return None
    return sum(error for error, _ in paired) / len(paired)


def pearson(x, y):
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.size != ya.size or xa.size < 2:
        return None
    xa = xa - xa.mean()
    ya = ya - ya.mean()
    denominator = math.sqrt(float(np.sum(xa * xa)) * float(np.sum(ya * ya)))
    if denominator == 0.0:
        return None
    return float(np.sum(xa * ya) / denominator)


def _mean_min_ade(gt_records, pred_records):
    values = [
        min_ade(pred["trajectories"], gt["waypoints"])
        for gt, pred in zip(gt_records, pred_records)
        if pred.get("trajectories")
    ]
    return sum(values) / len(values) if values else None


def planning_report(gt_records, pred_records, rouge_scores=None, tau=0.70, thresholds=None,
                    dt=0.5, comfort_dt=None):
    errors, fdes, weighted, comfort_scores = [], [], [], []
    l2_buckets = {1.0: [], 2.0: [], 3.0: []}
    for gt, pred in zip(gt_records, pred_records):
        target = np.asarray(gt["waypoints"], dtype=float)
        modes = pred.get("trajectories") or [pred["waypoints"]]
        best = min(modes, key=lambda mode: ade(mode, target))
        errors.append(ade(best, target))
        fdes.append(fde(best, target))
        weighted.append(weighted_ade(best, target))
        comfort_scores.append(comfort(best, dt=comfort_dt, thresholds=thresholds, spacing=dt)["score"])
        for seconds in l2_buckets:
            l2_buckets[seconds].append(l2_at(best, target, seconds, dt=dt))
    report = {
        "ADE": sum(errors) / len(errors) if errors else None,
        "FDE": sum(fdes) / len(fdes) if fdes else None,
        "wADE": sum(weighted) / len(weighted) if weighted else None,
        "minADE": _mean_min_ade(gt_records, pred_records),
        "Comfort": sum(comfort_scores) / len(comfort_scores) if comfort_scores else None,
        "L2@1s": sum(l2_buckets[1.0]) / len(l2_buckets[1.0]) if l2_buckets[1.0] else None,
        "L2@2s": sum(l2_buckets[2.0]) / len(l2_buckets[2.0]) if l2_buckets[2.0] else None,
        "L2@3s": sum(l2_buckets[3.0]) / len(l2_buckets[3.0]) if l2_buckets[3.0] else None,
    }
    if rouge_scores is not None:
        report["ADE@tau"] = ade_at_tau(errors, rouge_scores, tau)
        report["tau"] = tau
        report["pearson_r"] = pearson(rouge_scores, errors)
    return report, errors
