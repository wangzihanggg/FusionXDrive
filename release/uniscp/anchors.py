import numpy as np

from .vocab import SUGGESTION

TURN_LATERAL = 2.0
STOP_DISTANCE = 2.0
SLOW_RATIO = 0.6


def kmeans(points, k, seed=0, iters=100, n_init=10):
    data = np.asarray(points, dtype=float)
    if data.ndim != 2:
        raise ValueError("points must be 2-D")
    if data.shape[0] < k:
        raise ValueError("need at least k samples")
    rng = np.random.RandomState(seed)
    best_centers, best_inertia = None, np.inf
    for _ in range(n_init):
        centers = _kmeans_plus_plus(data, k, rng)
        for _ in range(iters):
            labels = _assign(data, centers)
            centers = _update(data, labels, centers, k)
        inertia = float(np.sum((data - centers[labels]) ** 2))
        if inertia < best_inertia - 1e-12:
            best_centers, best_inertia = centers, inertia
    labels = _assign(data, best_centers)
    order = np.lexsort((best_centers[:, 1], best_centers[:, 0]))
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return best_centers[order], remap[labels], float(best_inertia)


def _kmeans_plus_plus(data, k, rng):
    n = data.shape[0]
    centers = [data[rng.randint(n)]]
    for _ in range(1, k):
        d2 = np.min(((data[:, None, :] - np.array(centers)[None, :, :]) ** 2).sum(-1), axis=1)
        total = float(d2.sum())
        if total <= 0.0:
            centers.append(data[rng.randint(n)])
            continue
        idx = int(np.searchsorted(np.cumsum(d2 / total), rng.rand()))
        centers.append(data[min(idx, n - 1)])
    return np.array(centers)


def _assign(data, centers):
    d2 = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    return np.argmin(d2, axis=1)


def _update(data, labels, centers, k):
    updated = centers.copy()
    for idx in range(k):
        members = data[labels == idx]
        if members.size:
            updated[idx] = members.mean(axis=0)
    return updated


def nearest_anchor(trajectory, anchors):
    traj = np.asarray(trajectory, dtype=float).reshape(-1)
    centers = np.asarray(anchors, dtype=float).reshape(len(anchors), -1)
    d2 = ((centers - traj[None, :]) ** 2).sum(-1)
    return int(np.argmin(d2))


def classify_anchor(anchor):
    pts = np.asarray(anchor, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("anchor must be (T, 2)")
    x_end, y_end = float(pts[-1, 0]), float(pts[-1, 1])
    lateral = float(np.mean(np.abs(pts[:, 1])))
    if x_end <= STOP_DISTANCE:
        return "stop"
    if y_end >= TURN_LATERAL or (lateral >= TURN_LATERAL and y_end > 0):
        return "turn left"
    if y_end <= -TURN_LATERAL or (lateral >= TURN_LATERAL and y_end < 0):
        return "turn right"
    return "go straight"


def anchor_actions(anchors, slow_ratio=SLOW_RATIO):
    centers = np.asarray(anchors, dtype=float)
    actions = [classify_anchor(center) for center in centers]
    progress = np.array([max(float(center[-1, 0]), 0.0) for center in centers])
    straight = [i for i, action in enumerate(actions) if action == "go straight"]
    reference = float(np.median(progress[straight])) if straight else float(np.median(progress))
    for idx, action in enumerate(actions):
        if action == "go straight" and reference > 0 and progress[idx] < slow_ratio * reference:
            actions[idx] = "slow down"
    return actions


def fit_anchors(trajectories, k=8, seed=0):
    data = np.asarray(trajectories, dtype=float)
    flat = data.reshape(data.shape[0], -1)
    finite = np.all(np.isfinite(flat), axis=1)
    flat = flat[finite]
    data = data[finite]
    if flat.shape[0] < k:
        raise ValueError("not enough finite trajectories for %d anchors" % k)
    centers, labels, inertia = kmeans(flat, k, seed=seed)
    anchors = centers.reshape(k, *data.shape[1:])
    actions = anchor_actions(anchors)
    assert len(actions) == k and all(action in SUGGESTION for action in actions)
    return {"anchors": anchors, "labels": labels, "inertia": inertia, "actions": actions}
