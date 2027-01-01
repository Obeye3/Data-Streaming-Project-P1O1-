"""Array implementations of the PySAD 0.2.0 HST and rrcf 0.4.4 stream updates.

HST uses the same pre-order random cuts and reference-window masses as PySAD.
RRCF uses the same sequence of cuts, insertions, and evictions for stream batches.
The original implementations are exercised in verify_reproduction.py.
"""

from typing import NamedTuple

import numpy as np
from numba import njit


@njit
def _hst_cuts(node, depth, max_depth, lower, upper, draws, draw_index, axes, cuts):
    if depth == max_depth:
        return draw_index

    axis = draws[draw_index]
    low, high = lower[axis], upper[axis]
    cut = (low + high) / 2.0
    axes[node] = axis
    cuts[node] = cut

    upper[axis] = cut
    draw_index = _hst_cuts(2 * node, depth + 1, max_depth, lower, upper, draws, draw_index + 1, axes, cuts)
    upper[axis] = high
    lower[axis] = cut
    draw_index = _hst_cuts(2 * node + 1, depth + 1, max_depth, lower, upper, draws, draw_index, axes, cuts)
    lower[axis] = low
    return draw_index


@njit
def _hst_scores(features, batch_ends, lower, upper, draws, max_depth, window_size):
    num_trees = len(draws)
    internal_limit = 2 ** max_depth
    axes = np.zeros((num_trees, internal_limit), dtype=np.int16)
    cuts = np.zeros((num_trees, internal_limit))
    for tree in range(num_trees):
        _hst_cuts(1, 0, max_depth, lower.copy(), upper.copy(), draws[tree], 0, axes[tree], cuts[tree])

    reference = np.zeros((num_trees, 2 * internal_limit), dtype=np.int32)
    current = np.zeros_like(reference)
    scores = np.zeros(len(features))
    start = 0
    for stop in batch_ends:
        for row in range(start, stop):
            for tree in range(num_trees):
                node = 1
                while node < internal_limit:
                    current[tree, node] += 1
                    go_right = features[row, axes[tree, node]] > cuts[tree, node]
                    node = 2 * node + int(go_right)
                current[tree, node] += 1
            if (row + 1) % window_size == 0:
                reference, current = current, reference
                current.fill(0)

        masses = current if stop < window_size else reference
        for row in range(start, stop):
            for tree in range(num_trees):
                node = 1
                weight = 1
                while node < internal_limit:
                    scores[row] -= weight * masses[tree, node]
                    go_right = features[row, axes[tree, node]] > cuts[tree, node]
                    node = 2 * node + int(go_right)
                    weight *= 2
                scores[row] -= weight * masses[tree, node]
        start = stop
    return scores


def run_hst(features, batch_ends, num_trees=32, max_depth=15, window_size=250):
    draws = np.random.randint(features.shape[1], size=(num_trees, 2 ** max_depth - 1))
    return _hst_scores(
        features, batch_ends, features.min(axis=0), features.max(axis=0), draws, max_depth, window_size,
    )


class CutTreeNodes(NamedTuple):
    parent: np.ndarray
    left: np.ndarray
    right: np.ndarray
    mass: np.ndarray
    axis: np.ndarray
    cut: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@njit(cache=True, inline="always")
def _set_child(nodes, parent, old, new):
    if nodes.left[parent] == old:
        nodes.left[parent] = new
    else:
        nodes.right[parent] = new
    nodes.parent[new] = parent


@njit(cache=True, inline="always")
def _update_boxes(nodes, node):
    left, right = nodes.left[node], nodes.right[node]
    for axis in range(nodes.lower.shape[1]):
        nodes.lower[node, axis] = min(nodes.lower[left, axis], nodes.lower[right, axis])
        nodes.upper[node, axis] = max(nodes.upper[left, axis], nodes.upper[right, axis])


@njit(cache=True)
def _rrcf_forget(nodes, root, leaf, free, top):
    if nodes.mass[leaf] > 1:
        node = leaf
        while node != -1:
            nodes.mass[node] -= 1
            node = nodes.parent[node]
        return root, top

    parent = nodes.parent[leaf]
    free[top] = leaf
    if parent == -1:
        return -1, top + 1

    free[top + 1] = parent
    sibling = nodes.right[parent] if nodes.left[parent] == leaf else nodes.left[parent]
    grandparent = nodes.parent[parent]
    if grandparent == -1:
        nodes.parent[sibling] = -1
        return sibling, top + 2

    _set_child(nodes, grandparent, parent, sibling)
    node = grandparent
    while node != -1:
        nodes.mass[node] -= 1
        _update_boxes(nodes, node)
        node = nodes.parent[node]
    return root, top + 2


@njit(cache=True, inline="always")
def _rrcf_new_leaf(nodes, leaf, point):
    nodes.axis[leaf] = -1
    nodes.mass[leaf] = 1
    nodes.lower[leaf] = point
    nodes.upper[leaf] = point


@njit(cache=True, inline="always")
def _rrcf_find_duplicate(nodes, root, point):
    nearest = root
    while nodes.axis[nearest] != -1:
        if point[nodes.axis[nearest]] <= nodes.cut[nearest]:
            nearest = nodes.left[nearest]
        else:
            nearest = nodes.right[nearest]
    return nearest if (nodes.lower[nearest] == point).all() else -1


@njit(cache=True)
def _rrcf_insert(nodes, root, point, free, top, cumulative_spans):
    if root == -1:
        leaf = free[top - 1]
        _rrcf_new_leaf(nodes, leaf, point)
        nodes.parent[leaf] = -1
        return leaf, leaf, top - 1

    duplicate = _rrcf_find_duplicate(nodes, root, point)
    if duplicate != -1:
        node = duplicate
        while node != -1:
            nodes.mass[node] += 1
            node = nodes.parent[node]
        return root, duplicate, top

    node = root
    while True:
        if nodes.axis[node] == -1:
            # rrcf 0.4.4 stores a leaf bbox as one row. The upper assignment
            # overwrites the lower assignment, giving a zero span and axis 0.
            axis = 0
            cut = max(nodes.upper[node, axis], point[axis]) - np.random.uniform(0.0, 0.0)
            break
        span_sum = 0.0
        for axis in range(len(point)):
            span_sum += max(nodes.upper[node, axis], point[axis]) - min(nodes.lower[node, axis], point[axis])
            cumulative_spans[axis] = span_sum
        draw = np.random.uniform(0.0, span_sum)
        axis = np.searchsorted(cumulative_spans, draw, side="left")
        cut = min(nodes.lower[node, axis], point[axis]) + cumulative_spans[axis] - draw
        if cut <= nodes.lower[node, axis] or cut >= nodes.upper[node, axis]:
            break
        if point[nodes.axis[node]] <= nodes.cut[node]:
            node = nodes.left[node]
        else:
            node = nodes.right[node]

    parent = nodes.parent[node]
    branch, leaf = free[top - 1], free[top - 2]
    _rrcf_new_leaf(nodes, leaf, point)
    nodes.parent[leaf] = branch
    nodes.parent[node] = branch
    nodes.parent[branch] = parent
    nodes.axis[branch] = axis
    nodes.cut[branch] = cut
    nodes.mass[branch] = nodes.mass[node] + 1
    if cut <= nodes.lower[node, axis]:
        nodes.left[branch], nodes.right[branch] = leaf, node
    else:
        nodes.left[branch], nodes.right[branch] = node, leaf
    _update_boxes(nodes, branch)
    if parent == -1:
        root = branch
    else:
        _set_child(nodes, parent, node, branch)
    while parent != -1:
        nodes.mass[parent] += 1
        _update_boxes(nodes, parent)
        parent = nodes.parent[parent]
    return root, leaf, top - 2


@njit(cache=True, inline="always")
def _rrcf_codisp(nodes, node):
    result = 0.0
    parent = nodes.parent[node]
    while parent != -1:
        sibling = nodes.right[parent] if nodes.left[parent] == node else nodes.left[parent]
        result = max(result, nodes.mass[sibling] / nodes.mass[node])
        node = parent
        parent = nodes.parent[node]
    return result


@njit(cache=True)
def _rrcf_scores(features, batch_ends, seed, num_trees, tree_size):
    np.random.seed(seed)
    capacity = 2 * (tree_size + 2)
    count = num_trees * capacity
    n_features = features.shape[1]
    nodes = CutTreeNodes(
        np.empty(count, dtype=np.int32), np.empty(count, dtype=np.int32), np.empty(count, dtype=np.int32),
        np.empty(count, dtype=np.int32), np.empty(count, dtype=np.int32), np.empty(count),
        np.empty((count, n_features)), np.empty((count, n_features)),
    )
    free = np.arange(count, dtype=np.int32).reshape(num_trees, capacity)
    top = np.full(num_trees, capacity, dtype=np.int32)
    roots = np.full(num_trees, -1, dtype=np.int32)
    leaves = np.empty((num_trees, tree_size + 1), dtype=np.int32)
    cumulative_spans = np.empty(n_features)
    scores = np.zeros(len(features))
    start = 0
    for stop in batch_ends:
        for row in range(start, stop):
            # PySAD evicts when the tree already has > tree_size indexed points.
            # Its first eviction is id 1, so id 0 keeps its own slot.
            slot = (row - 1) % tree_size + 1 if row else 0
            for tree in range(num_trees):
                if row > tree_size:
                    roots[tree], top[tree] = _rrcf_forget(nodes, roots[tree], leaves[tree, slot], free[tree], top[tree])
                roots[tree], leaves[tree, slot], top[tree] = _rrcf_insert(
                    nodes, roots[tree], features[row], free[tree], top[tree], cumulative_spans,
                )
        for row in range(start, stop):
            for tree in range(num_trees):
                point = features[row]
                duplicate = _rrcf_find_duplicate(nodes, roots[tree], point)
                if duplicate != -1:
                    scores[row] += _rrcf_codisp(nodes, duplicate) / num_trees
                else:
                    root, leaf, free_top = _rrcf_insert(
                        nodes, roots[tree], point, free[tree], top[tree], cumulative_spans,
                    )
                    scores[row] += _rrcf_codisp(nodes, leaf) / num_trees
                    roots[tree], top[tree] = _rrcf_forget(nodes, root, leaf, free[tree], free_top)
        start = stop
    return scores


def run_rrcf(features, batch_ends, seed, num_trees=32, tree_size=256):
    return _rrcf_scores(features, batch_ends, seed, num_trees, tree_size)
