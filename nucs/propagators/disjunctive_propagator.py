###############################################################################
# __   _            _____    _____
# | \ | |          / ____|  / ____|
# |  \| |  _   _  | |      | (___
# | . ` | | | | | | |       \___ \
# | |\  | | |_| | | |____   ____) |
# |_| \_|  \__,_|  \_____| |_____/
#
# Fast constraint solving in Python  - https://github.com/yangeorget/nucs
#
# Copyright 2024-2026 - Yan Georget
###############################################################################
from collections.abc import Sequence

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    EVENT_MASK_MIN_MAX,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.propagators.explanations import INT32_MAX, INT32_MIN, explain_naive, write_kept_bounds, write_literal

# The earliest completion time of an empty set of tasks: small enough that adding durations to it stays below any
# real time, large enough that doing so cannot overflow.
NEG = -(1 << 60)

# The sort permutations kept in the state block, per direction (forward, then time-mirrored): the tasks by earliest
# start, by decreasing latest completion, by latest completion, by latest start and by earliest completion.
PERM_EST = 0
PERM_LCT_DESC = 1
PERM_LCT = 2
PERM_LST = 3
PERM_ECT = 4
PERM_NB = 5

# The rules of the explanation cost O(n^3), and its deletion calls the propagator 2n times: above this number of
# tasks, the explanation is the naive one.
EXPLAIN_TASK_CAP = 32

# The rules of the explanation, which explain_disjunctive tries on the bounds that the call read.
RULE_NONE = 0
RULE_OVERLOAD = 1  # the tasks inside [a, b] need more than b - a
RULE_EDGE_FINDING = 2  # i and the tasks inside [a, b] do not fit unless i is last
RULE_PRECEDENCES = 3  # each task that cannot start after i completes is before i
RULE_NOT_FIRST = 4  # i and the tasks that complete by b do not fit if i is first


def get_complexity_disjunctive(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    return n * n * n


def get_state_disjunctive(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of this propagator's state block: a cold flag, then the sort permutations of both directions,
    kept from one call to the next so that each sort starts from the order the previous call left, which bounds
    moving a little between calls barely changes.

    The permutations are untrailed: any permutation is a valid starting point, so a backtrack only makes the next
    sort do more work.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (0, 1 + 2 * PERM_NB * n)
    :rtype: tuple[int, int]
    """
    return 0, 1 + 2 * PERM_NB * n


@njit(cache=True)
def get_triggers_disjunctive(n: int, variable: int, parameters: NDArray) -> int:
    """
    This propagator is triggered whenever a bound of a start-time variable changes.

    :param n: the number of variables
    :type n: int
    :param variable: the variable index, unused here
    :type variable: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    return EVENT_MASK_MIN_MAX


@njit(cache=True)
def _sort(perm: NDArray, keys: NDArray, n: int) -> None:
    """
    Sorts the tasks by key then index, by insertion from the permutation's current order.

    :param perm: the permutation of the tasks, sorted in place
    :type perm: NDArray
    :param keys: the key of each task
    :type keys: NDArray
    :param n: the number of tasks
    :type n: int
    """
    for a in range(1, n):
        task = perm[a]
        key = keys[task]
        b = a - 1
        while b >= 0 and (keys[perm[b]] > key or (keys[perm[b]] == key and perm[b] > task)):
            perm[b + 1] = perm[b]
            b -= 1
        perm[b + 1] = task


@njit(cache=True)
def _rank(est: NDArray, n: int, perm: NDArray, keys: NDArray, rank: NDArray) -> None:
    """
    Sorts the tasks by earliest start and records each task's position, which is its leaf in the trees below.

    :param est: the earliest start times
    :type est: NDArray
    :param n: the number of tasks
    :type n: int
    :param perm: the permutation by earliest start, sorted in place
    :type perm: NDArray
    :param keys: scratch for the sort keys
    :type keys: NDArray
    :param rank: the leaf of each task, written
    :type rank: NDArray
    """
    for i in range(n):
        keys[i] = est[i]
    _sort(perm, keys, n)
    for r in range(n):
        rank[perm[r]] = r


@njit(cache=True)
def _theta_set(size: int, leaf: int, sp: NDArray, ect: NDArray, duration: int, completion: int) -> None:
    """
    Sets a leaf of a Theta-tree and updates its ancestors: a node holds the total duration of its tasks and their
    earliest completion time, ``ect = max(ect_right, ect_left + sp_right)``.

    :param size: the number of leaves, a power of 2
    :type size: int
    :param leaf: the leaf, the task's rank by earliest start
    :type leaf: int
    :param sp: the total durations
    :type sp: NDArray
    :param ect: the earliest completion times
    :type ect: NDArray
    :param duration: the task's duration, 0 to take it out
    :type duration: int
    :param completion: the task's earliest completion, NEG to take it out
    :type completion: int
    """
    k = size + leaf
    sp[k] = duration
    ect[k] = completion
    k >>= 1
    while k >= 1:
        left = k << 1
        right = left + 1
        sp[k] = sp[left] + sp[right]
        ect[k] = max(ect[right], ect[left] + sp[right])
        k >>= 1


@njit(cache=True)
def _theta_clear(size: int, sp: NDArray, ect: NDArray) -> None:
    """
    Empties a Theta-tree.

    :param size: the number of leaves
    :type size: int
    :param sp: the total durations
    :type sp: NDArray
    :param ect: the earliest completion times
    :type ect: NDArray
    """
    for k in range(size << 1):
        sp[k] = 0
        ect[k] = NEG


@njit(cache=True)
def _lambda_pull(k: int, sp: NDArray, ect: NDArray, spb: NDArray, ectb: NDArray, rsp: NDArray, rect: NDArray) -> None:
    """
    Updates a node of a Theta-Lambda tree from its children: the Theta part as in a Theta-tree, and the largest total
    duration and earliest completion reachable by adding at most one gray (Lambda) task, with the gray task
    responsible for each.

    :param k: the node
    :type k: int
    :param sp: the total durations of the Theta tasks
    :type sp: NDArray
    :param ect: the earliest completion times of the Theta tasks
    :type ect: NDArray
    :param spb: the total durations with at most one gray task
    :type spb: NDArray
    :param ectb: the earliest completion times with at most one gray task
    :type ectb: NDArray
    :param rsp: the gray task responsible for spb, or -1
    :type rsp: NDArray
    :param rect: the gray task responsible for ectb, or -1
    :type rect: NDArray
    """
    left = k << 1
    right = left + 1
    sp[k] = sp[left] + sp[right]
    ect[k] = max(ect[right], ect[left] + sp[right])
    a = spb[left] + sp[right]
    b = sp[left] + spb[right]
    if a >= b:
        spb[k] = a
        rsp[k] = rsp[left]
    else:
        spb[k] = b
        rsp[k] = rsp[right]
    x = ectb[right]
    y = ect[left] + spb[right]
    z = ectb[left] + sp[right]
    if x >= y and x >= z:
        ectb[k] = x
        rect[k] = rect[right]
    elif y >= z:
        ectb[k] = y
        rect[k] = rsp[right]
    else:
        ectb[k] = z
        rect[k] = rect[left]


@njit(cache=True)
def _lambda_set(
    size: int,
    leaf: int,
    sp: NDArray,
    ect: NDArray,
    spb: NDArray,
    ectb: NDArray,
    rsp: NDArray,
    rect: NDArray,
    duration: int,
    completion: int,
    gray: int,
) -> None:
    """
    Sets a leaf of a Theta-Lambda tree and updates its ancestors.

    :param size: the number of leaves
    :type size: int
    :param leaf: the leaf
    :type leaf: int
    :param sp: the total durations of the Theta tasks
    :type sp: NDArray
    :param ect: the earliest completion times of the Theta tasks
    :type ect: NDArray
    :param spb: the total durations with at most one gray task
    :type spb: NDArray
    :param ectb: the earliest completion times with at most one gray task
    :type ectb: NDArray
    :param rsp: the gray task responsible for spb, or -1
    :type rsp: NDArray
    :param rect: the gray task responsible for ectb, or -1
    :type rect: NDArray
    :param duration: the gray task's duration, 0 to take the leaf out
    :type duration: int
    :param completion: the gray task's earliest completion, NEG to take the leaf out
    :type completion: int
    :param gray: the gray task, or -1 to take the leaf out
    :type gray: int
    """
    k = size + leaf
    sp[k] = 0
    ect[k] = NEG
    spb[k] = duration
    ectb[k] = completion
    rsp[k] = gray
    rect[k] = gray
    k >>= 1
    while k >= 1:
        _lambda_pull(k, sp, ect, spb, ectb, rsp, rect)
        k >>= 1


@njit(cache=True)
def _edge_finding(
    est: NDArray,
    lct: NDArray,
    p: NDArray,
    n: int,
    size: int,
    perms: NDArray,
    keys: NDArray,
    rank: NDArray,
    new: NDArray,
    sp: NDArray,
    ect: NDArray,
    spb: NDArray,
    ectb: NDArray,
    rsp: NDArray,
    rect: NDArray,
) -> bool:
    """
    Overload checking and edge finding, in O(n log n) with Vilim's Theta-Lambda tree: raises the earliest starts.

    With Theta the tasks that complete by some latest completion time L, the resource is overloaded when Theta
    cannot complete by L, and a task t that may complete later must follow all of Theta, so start at ECT(Theta),
    when Theta and t together cannot complete by L. Taking the windows L by decreasing value, the tasks completing
    after L are gray, and the gray task responsible for the largest completion time is updated and dropped until
    no gray task overflows L.

    :param est: the earliest start times, raised in place
    :type est: NDArray
    :param lct: the latest completion times
    :type lct: NDArray
    :param p: the durations
    :type p: NDArray
    :param n: the number of tasks
    :type n: int
    :param size: the number of leaves of the trees, a power of 2 at least n
    :type size: int
    :param perms: this direction's sort permutations
    :type perms: NDArray
    :param keys: scratch for the sort keys
    :type keys: NDArray
    :param rank: scratch for the leaf of each task
    :type rank: NDArray
    :param new: scratch for the new bounds
    :type new: NDArray
    :param sp: the tree's total durations
    :type sp: NDArray
    :param ect: the tree's earliest completion times
    :type ect: NDArray
    :param spb: the tree's total durations with a gray task
    :type spb: NDArray
    :param ectb: the tree's earliest completion times with a gray task
    :type ectb: NDArray
    :param rsp: the gray task responsible for spb
    :type rsp: NDArray
    :param rect: the gray task responsible for ectb
    :type rect: NDArray

    :return: False when the resource is overloaded, True otherwise
    :rtype: bool
    """
    _rank(est, n, perms[PERM_EST], keys, rank)
    for k in range(size << 1):
        sp[k] = spb[k] = 0
        ect[k] = ectb[k] = NEG
        rsp[k] = rect[k] = -1
    for i in range(n):
        k = size + rank[i]
        sp[k] = spb[k] = p[i]
        ect[k] = ectb[k] = est[i] + p[i]
    for k in range(size - 1, 0, -1):
        _lambda_pull(k, sp, ect, spb, ectb, rsp, rect)
    for i in range(n):
        keys[i] = -lct[i]
        new[i] = est[i]
    order = perms[PERM_LCT_DESC]
    _sort(order, keys, n)
    for q in range(n):
        j = order[q]
        bound = lct[j]
        if ect[1] > bound:
            return False
        while ectb[1] > bound:
            i = rect[1]
            new[i] = max(new[i], ect[1])
            _lambda_set(size, rank[i], sp, ect, spb, ectb, rsp, rect, 0, NEG, -1)
        _lambda_set(size, rank[j], sp, ect, spb, ectb, rsp, rect, p[j], est[j] + p[j], j)
    for i in range(n):
        est[i] = new[i]
    return True


@njit(cache=True)
def _not_last(
    est: NDArray,
    lct: NDArray,
    p: NDArray,
    n: int,
    size: int,
    perms: NDArray,
    keys: NDArray,
    rank: NDArray,
    new: NDArray,
    in_theta: NDArray,
    sp: NDArray,
    ect: NDArray,
) -> None:
    """
    Not-last, in O(n log n) with a Theta-tree, as Vilim formulates it and Gecode implements it: lowers the latest
    completion times.

    Taking the tasks i by latest completion, Theta collects the tasks whose latest start is below lct_i. When the
    tasks of Theta other than i cannot all complete before i's latest start, i is not last among them, so it must
    complete by the largest latest start in Theta. The tasks inserted on the way get the same test against Theta.

    :param est: the earliest start times
    :type est: NDArray
    :param lct: the latest completion times, lowered in place
    :type lct: NDArray
    :param p: the durations
    :type p: NDArray
    :param n: the number of tasks
    :type n: int
    :param size: the number of leaves of the tree
    :type size: int
    :param perms: this direction's sort permutations
    :type perms: NDArray
    :param keys: scratch for the sort keys
    :type keys: NDArray
    :param rank: scratch for the leaf of each task
    :type rank: NDArray
    :param new: scratch for the new bounds
    :type new: NDArray
    :param in_theta: scratch for Theta's membership
    :type in_theta: NDArray
    :param sp: the tree's total durations
    :type sp: NDArray
    :param ect: the tree's earliest completion times
    :type ect: NDArray
    """
    _rank(est, n, perms[PERM_EST], keys, rank)
    _theta_clear(size, sp, ect)
    by_lct = perms[PERM_LCT]
    for i in range(n):
        keys[i] = lct[i]
    _sort(by_lct, keys, n)
    by_lst = perms[PERM_LST]
    for i in range(n):
        keys[i] = lct[i] - p[i]
        new[i] = lct[i]
        in_theta[i] = 0
    _sort(by_lst, keys, n)
    q = 0
    for a in range(n):
        i = by_lct[a]
        j = -1
        while q < n and lct[i] > lct[by_lst[q]] - p[by_lst[q]]:
            k = by_lst[q]
            if j >= 0 and ect[1] > lct[k] - p[k] and lct[j] - p[j] < new[k]:
                new[k] = lct[j] - p[j]
            j = k
            _theta_set(size, rank[k], sp, ect, p[k], est[k] + p[k])
            in_theta[k] = 1
            q += 1
        if j >= 0:
            if in_theta[i]:
                _theta_set(size, rank[i], sp, ect, 0, NEG)
                completion = ect[1]
                _theta_set(size, rank[i], sp, ect, p[i], est[i] + p[i])
            else:
                completion = ect[1]
            if completion > lct[i] - p[i] and lct[j] - p[j] < new[i]:
                new[i] = lct[j] - p[j]
    for i in range(n):
        lct[i] = new[i]


@njit(cache=True)
def _detectable_precedences(
    est: NDArray,
    lct: NDArray,
    p: NDArray,
    n: int,
    size: int,
    perms: NDArray,
    keys: NDArray,
    rank: NDArray,
    new: NDArray,
    in_theta: NDArray,
    sp: NDArray,
    ect: NDArray,
) -> None:
    """
    Detectable precedences, in O(n log n) with a Theta-tree: raises the earliest start times.

    A precedence i before j is detectable when j cannot run before i, i.e. when i's latest start is below j's
    earliest completion. Taking the tasks j by earliest completion, Theta collects the tasks whose latest start is
    below it, and j starts no earlier than the earliest completion of Theta without j.

    :param est: the earliest start times, raised in place
    :type est: NDArray
    :param lct: the latest completion times
    :type lct: NDArray
    :param p: the durations
    :type p: NDArray
    :param n: the number of tasks
    :type n: int
    :param size: the number of leaves of the tree
    :type size: int
    :param perms: this direction's sort permutations
    :type perms: NDArray
    :param keys: scratch for the sort keys
    :type keys: NDArray
    :param rank: scratch for the leaf of each task
    :type rank: NDArray
    :param new: scratch for the new bounds
    :type new: NDArray
    :param in_theta: scratch for Theta's membership
    :type in_theta: NDArray
    :param sp: the tree's total durations
    :type sp: NDArray
    :param ect: the tree's earliest completion times
    :type ect: NDArray
    """
    _rank(est, n, perms[PERM_EST], keys, rank)
    _theta_clear(size, sp, ect)
    by_ect = perms[PERM_ECT]
    for i in range(n):
        keys[i] = est[i] + p[i]
    _sort(by_ect, keys, n)
    by_lst = perms[PERM_LST]
    for i in range(n):
        keys[i] = lct[i] - p[i]
        new[i] = est[i]
        in_theta[i] = 0
    _sort(by_lst, keys, n)
    q = 0
    for a in range(n):
        j = by_ect[a]
        completion_j = est[j] + p[j]
        while q < n and lct[by_lst[q]] - p[by_lst[q]] < completion_j:
            i = by_lst[q]
            _theta_set(size, rank[i], sp, ect, p[i], est[i] + p[i])
            in_theta[i] = 1
            q += 1
        if in_theta[j]:
            _theta_set(size, rank[j], sp, ect, 0, NEG)
            completion = ect[1]
            _theta_set(size, rank[j], sp, ect, p[j], est[j] + p[j])
        else:
            completion = ect[1]
        new[j] = max(new[j], completion)
    for j in range(n):
        est[j] = new[j]


@njit(cache=True)
def compute_domains_disjunctive(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the disjunctive (unary resource) constraint: tasks with start times ``domains`` and constant
    durations ``parameters`` must not overlap in time, i.e. for all i != j either ``s_i + p_i <= s_j`` or
    ``s_j + p_j <= s_i``.

    Filtering combines overload checking, edge finding, not-first/not-last and detectable precedences, each in
    O(n log n) with Vilim's Theta-trees as Gecode does, and each run on the tasks then on their time-mirrored image
    (``est' = -lct``, ``lct' = -est``) to prune the other bound. One pass does not reach the rules' common fixpoint,
    so the propagator is not idempotent and the engine calls it again after a pass that changed a bound. Not-last is
    Gecode's: on jobshop instances under the same search, the trees are Gecode's, failure for failure.

    :param domains: the domains of the start-time variables, one per task
    :type domains: NDArray
    :param parameters: the durations, one constant per task in the same order as the variables
    :type parameters: NDArray
    :param prop_state: this propagator's state block: a cold flag then the sort permutations of both directions
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains)
    if n <= 1:
        return PROP_ENTAILMENT
    perms = prop_state[1:].reshape(2, PERM_NB, n)
    if prop_state[0] == 0:  # cold: the block is zeroed at solver init, so the permutations are not yet any
        prop_state[0] = 1
        for direction in range(2):
            for perm in range(PERM_NB):
                for i in range(n):
                    perms[direction, perm, i] = i
    size = 1
    while size < n:
        size <<= 1
    tree_nb = size << 1
    buffer = np.empty(9 * n + 6 * tree_nb, dtype=np.int64)
    est = buffer[:n]
    lct = buffer[n : 2 * n]
    mest = buffer[2 * n : 3 * n]
    mlct = buffer[3 * n : 4 * n]
    p = buffer[4 * n : 5 * n]
    keys = buffer[5 * n : 6 * n]
    rank = buffer[6 * n : 7 * n]
    new = buffer[7 * n : 8 * n]
    in_theta = buffer[8 * n : 9 * n]
    trees = buffer[9 * n :].reshape(6, tree_nb)
    sp, ect, spb, ectb, rsp, rect = trees[0], trees[1], trees[2], trees[3], trees[4], trees[5]
    bound_nb = 0
    for i in range(n):
        est[i] = domains[i, DOMAIN_MIN]
        p[i] = parameters[i]
        lct[i] = domains[i, DOMAIN_MAX] + p[i]
        if domains[i, DOMAIN_MIN] == domains[i, DOMAIN_MAX]:
            bound_nb += 1
    forward = perms[0]
    mirrored = perms[1]
    if not _edge_finding(est, lct, p, n, size, forward, keys, rank, new, sp, ect, spb, ectb, rsp, rect):
        return PROP_INCONSISTENCY
    for i in range(n):
        mest[i] = -lct[i]
        mlct[i] = -est[i]
    if not _edge_finding(mest, mlct, p, n, size, mirrored, keys, rank, new, sp, ect, spb, ectb, rsp, rect):
        return PROP_INCONSISTENCY
    for i in range(n):
        lct[i] = -mest[i]
    _not_last(est, lct, p, n, size, forward, keys, rank, new, in_theta, sp, ect)
    for i in range(n):
        mest[i] = -lct[i]
        mlct[i] = -est[i]
    _not_last(mest, mlct, p, n, size, mirrored, keys, rank, new, in_theta, sp, ect)  # not-first
    for i in range(n):
        est[i] = -mlct[i]
    _detectable_precedences(est, lct, p, n, size, forward, keys, rank, new, in_theta, sp, ect)
    for i in range(n):
        mest[i] = -lct[i]
        mlct[i] = -est[i]
    _detectable_precedences(mest, mlct, p, n, size, mirrored, keys, rank, new, in_theta, sp, ect)
    for i in range(n):
        lct[i] = -mest[i]
    for i in range(n):
        if est[i] + p[i] > lct[i]:
            return PROP_INCONSISTENCY
    for i in range(n):
        domains[i, DOMAIN_MIN] = max(domains[i, DOMAIN_MIN], est[i])
        domains[i, DOMAIN_MAX] = min(domains[i, DOMAIN_MAX], lct[i] - p[i])
    if bound_nb == n:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def disjunctive_forces(
    box: NDArray, work: NDArray, parameters: NDArray, state: NDArray, var_idx: int, side: int, value: int
) -> bool:
    """
    Tells whether one call of the propagator on a box fails, or sets a literal.

    :param box: the bounds of the start times
    :type box: NDArray
    :param work: a scratch array of the shape of box, which the call writes
    :type work: NDArray
    :param parameters: the durations
    :type parameters: NDArray
    :param state: a state block of the propagator, which keeps its sort permutations
    :type state: NDArray
    :param var_idx: the variable of the literal, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [s >= value], DOMAIN_MAX for [s <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int

    :return: True when the call fails, or sets the literal
    :rtype: bool
    """
    work[:] = box
    if compute_domains_disjunctive(work, parameters, state) == PROP_INCONSISTENCY:
        return True
    if var_idx < 0:
        return False
    if side == DOMAIN_MIN:
        return work[var_idx, DOMAIN_MIN] >= value
    return work[var_idx, DOMAIN_MAX] <= value


@njit(cache=True, inline="always")
def write_task_literal(out: NDArray, row: int, k: int, side: int, value: int, mirrored: bool, p_k: int) -> int:
    """
    Writes [s_k >= value] or [s_k <= value] of the oriented box, as a literal of the start times: in the mirrored box,
    the start time of k is -s_k - p_k.

    :param out: the explanation
    :type out: NDArray
    :param row: the next row of out
    :type row: int
    :param k: the task
    :type k: int
    :param side: DOMAIN_MIN or DOMAIN_MAX, in the oriented box
    :type side: int
    :param value: the value of the literal, in the oriented box
    :type value: int
    :param mirrored: whether the box is mirrored
    :type mirrored: bool
    :param p_k: the duration of k
    :type p_k: int

    :return: the next row
    :rtype: int
    """
    if mirrored:
        return write_literal(out, row, k, DOMAIN_MAX if side == DOMAIN_MIN else DOMAIN_MIN, -value - p_k)
    return write_literal(out, row, k, side, value)


@njit(cache=True, inline="always")
def find_overload(est: NDArray, lst: NDArray, p: NDArray) -> tuple[int, int, int]:
    """
    Finds the window [a, b] of an overload with the fewest tasks: the tasks with est >= a and lct <= b need more than
    b - a.

    :param est: the earliest start times
    :type est: NDArray
    :param lst: the latest start times
    :type lst: NDArray
    :param p: the durations
    :type p: NDArray

    :return: the number of rows of the explanation (2n + 1 when there is none), a and b
    :rtype: tuple[int, int, int]
    """
    n = len(est)
    best_rows = 2 * n + 1
    best_a = 0
    best_b = 0
    for x in range(n):
        a = est[x]
        for y in range(n):
            b = lst[y] + p[y]
            energy = 0
            count = 0
            for k in range(n):
                if est[k] >= a and lst[k] + p[k] <= b:
                    energy += p[k]
                    count += 1
            if count > 0 and energy > b - a and 2 * count < best_rows:
                best_rows = 2 * count
                best_a = a
                best_b = b
    return best_rows, best_a, best_b


@njit(cache=True, inline="always")
def find_edge_finding(
    est: NDArray, lst: NDArray, p: NDArray, order: NDArray, i: int, v: int
) -> tuple[int, int, int, int]:
    """
    Finds the edge finding with the fewest tasks that gives [s_i >= v]: the tasks of Omega (est >= a, lct <= b) and i
    (est_i >= a) need more than b - a, thus i is last; the tasks of Omega with est >= a2 then complete by
    a2 + their durations >= v at least. A window costs O(n): its tasks, taken by decreasing est, give each a2 and its
    tail in one pass.

    :param est: the earliest start times
    :type est: NDArray
    :param lst: the latest start times
    :type lst: NDArray
    :param p: the durations
    :type p: NDArray
    :param order: the tasks by decreasing earliest start time
    :type order: NDArray
    :param i: the task of the literal
    :type i: int
    :param v: the value of the literal
    :type v: int

    :return: the number of rows of the explanation (2n + 1 when there is none), a, b and a2
    :rtype: tuple[int, int, int, int]
    """
    n = len(est)
    best_rows = 2 * n + 1
    best = (0, 0, 0)
    for x in range(n):
        a = est[x]
        if a > est[i]:
            continue
        for y in range(n):
            if y == i:
                continue
            b = lst[y] + p[y]
            energy = 0
            count = 0
            for k in range(n):
                if k != i and est[k] >= a and lst[k] + p[k] <= b:
                    energy += p[k]
                    count += 1
            if count == 0 or a + energy + p[i] <= b or 1 + 2 * count >= best_rows:
                continue
            # tail is the duration of the tasks of Omega taken so far, all with est >= a2, thus a2 + tail <= ECT
            tail = 0
            for q in range(n):
                k = order[q]
                if k != i and est[k] >= a and lst[k] + p[k] <= b:
                    tail += p[k]
                    if est[k] + tail >= v:
                        best_rows = 1 + 2 * count
                        best = (a, b, est[k])
                        break
    return best_rows, best[0], best[1], best[2]


@njit(cache=True, inline="always")
def find_precedences(est: NDArray, lst: NDArray, p: NDArray, i: int, v: int) -> tuple[int, int]:
    """
    Finds the detectable precedences with the fewest tasks that give [s_i >= v]: each task k with lst_k < est_i + p_i
    is before i, thus the tasks of them with est >= a2 complete by a2 + their durations >= v at least.

    :param est: the earliest start times
    :type est: NDArray
    :param lst: the latest start times
    :type lst: NDArray
    :param p: the durations
    :type p: NDArray
    :param i: the task of the literal
    :type i: int
    :param v: the value of the literal
    :type v: int

    :return: the number of rows of the explanation (2n + 1 when there is none), and a2
    :rtype: tuple[int, int]
    """
    n = len(est)
    best_rows = 2 * n + 1
    best_a2 = 0
    for z in range(n):
        a2 = est[z]
        tail = 0
        count = 0
        for k in range(n):
            if k != i and lst[k] < est[i] + p[i] and est[k] >= a2:
                tail += p[k]
                count += 1
        if count > 0 and a2 + tail >= v and 1 + 2 * count < best_rows:
            best_rows = 1 + 2 * count
            best_a2 = a2
    return best_rows, best_a2


@njit(cache=True, inline="always")
def find_not_first(est: NDArray, lst: NDArray, p: NDArray, i: int, v: int) -> tuple[int, int]:
    """
    Finds the not-first with the fewest tasks that gives [s_i >= v]: the tasks of Omega (lct <= b, est + p >= v) and i
    do not fit in [est_i, b] if i is first, thus a task of Omega is before i, and completes by v at least.

    :param est: the earliest start times
    :type est: NDArray
    :param lst: the latest start times
    :type lst: NDArray
    :param p: the durations
    :type p: NDArray
    :param i: the task of the literal
    :type i: int
    :param v: the value of the literal
    :type v: int

    :return: the number of rows of the explanation (2n + 1 when there is none), and b
    :rtype: tuple[int, int]
    """
    n = len(est)
    best_rows = 2 * n + 1
    best_b = 0
    for y in range(n):
        if y == i:
            continue
        b = lst[y] + p[y]
        energy = 0
        count = 0
        for k in range(n):
            if k != i and lst[k] + p[k] <= b and est[k] + p[k] >= v:
                energy += p[k]
                count += 1
        if count > 0 and est[i] + p[i] + energy > b and 1 + 2 * count < best_rows:
            best_rows = 1 + 2 * count
            best_b = b
    return best_rows, best_b


@njit(cache=True, inline="always")
def write_rule(
    est: NDArray,
    lst: NDArray,
    p: NDArray,
    rule: int,
    i: int,
    v: int,
    a: int,
    b: int,
    a2: int,
    mirrored: bool,
    out: NDArray,
) -> int:
    """
    Writes the explanation of a rule that find_overload, find_edge_finding, find_precedences or find_not_first found.

    :param est: the earliest start times of the oriented box
    :type est: NDArray
    :param lst: the latest start times of the oriented box
    :type lst: NDArray
    :param p: the durations
    :type p: NDArray
    :param rule: one of the RULE_* constants
    :type rule: int
    :param i: the task of the literal, unused for an overload
    :type i: int
    :param v: the value of the literal in the oriented box, unused for an overload
    :type v: int
    :param a: the start of the window
    :type a: int
    :param b: the end of the window
    :type b: int
    :param a2: the start of the tasks that complete before i
    :type a2: int
    :param mirrored: whether the box is mirrored
    :type mirrored: bool
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    n = len(est)
    row = 0
    if rule == RULE_OVERLOAD:
        for k in range(n):
            if est[k] >= a and lst[k] + p[k] <= b:
                row = write_task_literal(out, row, k, DOMAIN_MIN, a, mirrored, p[k])
                row = write_task_literal(out, row, k, DOMAIN_MAX, b - p[k], mirrored, p[k])
    elif rule == RULE_EDGE_FINDING:
        row = write_task_literal(out, row, i, DOMAIN_MIN, a, mirrored, p[i])
        for k in range(n):
            if k != i and est[k] >= a and lst[k] + p[k] <= b:
                row = write_task_literal(out, row, k, DOMAIN_MIN, a2 if est[k] >= a2 else a, mirrored, p[k])
                row = write_task_literal(out, row, k, DOMAIN_MAX, b - p[k], mirrored, p[k])
    elif rule == RULE_PRECEDENCES:
        latest = NEG
        for k in range(n):
            if k != i and lst[k] < est[i] + p[i] and est[k] >= a2:
                latest = max(latest, lst[k])
                row = write_task_literal(out, row, k, DOMAIN_MIN, a2, mirrored, p[k])
                row = write_task_literal(out, row, k, DOMAIN_MAX, lst[k], mirrored, p[k])
        row = write_task_literal(out, row, i, DOMAIN_MIN, latest - p[i] + 1, mirrored, p[i])
    else:
        energy = 0
        for k in range(n):
            if k != i and lst[k] + p[k] <= b and est[k] + p[k] >= v:
                energy += p[k]
                row = write_task_literal(out, row, k, DOMAIN_MIN, v - p[k], mirrored, p[k])
                row = write_task_literal(out, row, k, DOMAIN_MAX, b - p[k], mirrored, p[k])
        row = write_task_literal(out, row, i, DOMAIN_MIN, b - p[i] - energy + 1, mirrored, p[i])
    return row


@njit(cache=True, inline="always")
def explain_disjunctive_by_deletion(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, by deletion, as explain_mul_eq does: from the bounds that the call read, each
    bound in turn is widened to the bound of int32, and stays widened when one call of the propagator on the box still
    fails, or still sets the literal. The call itself is the test, thus the chain of the rules in one call needs no
    special case. The loop is the one of explain_mul_eq with another propagator call (see write_kept_bounds). The box
    that the call read gives the literal, and each widening that the loop keeps gives it too, thus the box that is left
    gives it.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the durations
    :type parameters: NDArray
    :param var_idx: the variable of the literal, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [s >= value], DOMAIN_MAX for [s <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    n = len(domains)
    box = domains.copy()
    work = np.empty_like(box)
    state = np.zeros(1 + 2 * PERM_NB * n, dtype=np.int32)
    for i in range(n):
        for bound_side in (DOMAIN_MIN, DOMAIN_MAX):
            bound = box[i, bound_side]
            box[i, bound_side] = INT32_MIN if bound_side == DOMAIN_MIN else INT32_MAX
            if not disjunctive_forces(box, work, parameters, state, var_idx, side, value):
                box[i, bound_side] = bound
    return write_kept_bounds(box, out)


@njit(cache=True)
def explain_disjunctive(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of the disjunctive constraint (design/proposals/lcg.md, 5.3) by the rules of the
    unary resource on the bounds that the call read, else by deletion:

    - a failure: an overload, a window [a, b] whose tasks need more than b - a;
    - [s_i >= v]: the edge finding, the detectable precedences or the not-first with the fewest tasks that gives it;
      [s_i <= v] is the same on the mirrored box, where the start time of k is -s_k - p_k.

    The propagator chains its rules in one call, each on the bounds that the rules before it wrote. A literal or a
    failure that only this chain gives is explained by deletion (explain_disjunctive_by_deletion), which calls the
    propagator 2n times. The rules cost O(n^3): above EXPLAIN_TASK_CAP tasks, the explanation is the naive one. The
    explanation allocates the oriented bounds and the order of the tasks: the signature of the explain functions gives
    no state.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the durations
    :type parameters: NDArray
    :param var_idx: the variable of the literal, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [s >= value], DOMAIN_MAX for [s <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    n = len(domains)
    if n > EXPLAIN_TASK_CAP:
        return explain_naive(domains, parameters, var_idx, side, value, out)
    mirrored = var_idx >= 0 and side == DOMAIN_MAX
    bounds = np.empty((4, n), dtype=np.int64)
    est = bounds[0]
    lst = bounds[1]
    p = bounds[2]
    order = bounds[3]
    for k in range(n):
        p[k] = parameters[k]
        if mirrored:
            est[k] = -domains[k, DOMAIN_MAX] - p[k]
            lst[k] = -domains[k, DOMAIN_MIN] - p[k]
        else:
            est[k] = domains[k, DOMAIN_MIN]
            lst[k] = domains[k, DOMAIN_MAX]
    # the tasks by decreasing est, by an insertion sort: n is at most EXPLAIN_TASK_CAP
    for k in range(n):
        q = k
        while q > 0 and est[order[q - 1]] < est[k]:
            order[q] = order[q - 1]
            q -= 1
        order[q] = k
    rule = RULE_NONE
    a = 0
    b = 0
    a2 = 0
    v = 0
    if var_idx < 0:
        rows, a, b = find_overload(est, lst, p)
        if rows <= 2 * n:
            rule = RULE_OVERLOAD
    else:
        v = -value - p[var_idx] if mirrored else value
        best_rows, a, b, a2 = find_edge_finding(est, lst, p, order, var_idx, v)
        if best_rows <= 2 * n:
            rule = RULE_EDGE_FINDING
        rows, found_a2 = find_precedences(est, lst, p, var_idx, v)
        if rows < best_rows:
            best_rows = rows
            rule = RULE_PRECEDENCES
            a2 = found_a2
        rows, found_b = find_not_first(est, lst, p, var_idx, v)
        if rows < best_rows:
            rule = RULE_NOT_FIRST
            b = found_b
    if rule == RULE_NONE:
        return explain_disjunctive_by_deletion(domains, parameters, var_idx, side, value, out)
    return write_rule(est, lst, p, rule, var_idx, v, a, b, a2, mirrored, out)
