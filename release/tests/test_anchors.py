import numpy as np

from uniscp.anchors import anchor_actions, classify_anchor, fit_anchors, kmeans, nearest_anchor
from uniscp.vocab import SUGGESTION


def _straight(scale=1.0):
    return np.array([[5.0 * step * scale, 0.0] for step in range(1, 9)])


def _turn(lateral=5.0):
    return np.array([[5.0 * step, lateral * step / 8.0] for step in range(1, 9)])


def test_kmeans_separates_two_clusters():
    rng = np.random.RandomState(0)
    left = rng.normal(loc=-10.0, scale=0.1, size=(50, 2))
    right = rng.normal(loc=10.0, scale=0.1, size=(50, 2))
    data = np.vstack([left, right])
    centers, labels, inertia = kmeans(data, 2, seed=0)
    assert centers.shape == (2, 2)
    assert np.allclose(np.sort(centers[:, 0]), [-10.0, 10.0], atol=0.5)
    assert len(set(labels[:50])) == 1 and len(set(labels[50:])) == 1
    assert labels[0] != labels[50]
    assert inertia < 5.0


def test_kmeans_is_deterministic():
    rng = np.random.RandomState(1)
    data = rng.normal(size=(40, 4))
    first = kmeans(data, 3, seed=7)
    second = kmeans(data, 3, seed=7)
    assert np.allclose(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_classify_anchor_actions():
    assert classify_anchor(_straight()) == "go straight"
    assert classify_anchor(np.zeros((8, 2))) == "stop"
    assert classify_anchor(_turn(5.0)) == "turn left"
    assert classify_anchor(_turn(-5.0)) == "turn right"


def test_anchor_actions_assigns_slow_down():
    anchors = np.stack([
        _straight(1.0),
        _straight(0.35),
        _turn(6.0),
        np.zeros((8, 2)),
    ])
    actions = anchor_actions(anchors)
    assert actions[0] == "go straight"
    assert actions[1] == "slow down"
    assert actions[2] == "turn left"
    assert actions[3] == "stop"


def test_fit_anchors_and_lookup():
    trajectories = np.stack([_straight(1.0)] * 10 + [_turn(6.0)] * 10 + [_turn(-6.0)] * 10 + [np.zeros((8, 2))] * 10)
    fitted = fit_anchors(trajectories, k=4, seed=0)
    assert fitted["anchors"].shape == (4, 8, 2)
    assert len(fitted["actions"]) == 4
    assert all(action in SUGGESTION for action in fitted["actions"])
    index = nearest_anchor(_straight(1.0), fitted["anchors"])
    assert 0 <= index < 4
    repeated = fit_anchors(trajectories, k=4, seed=0)
    assert np.allclose(fitted["anchors"], repeated["anchors"])
