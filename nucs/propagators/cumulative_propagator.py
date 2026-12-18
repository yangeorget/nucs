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


def get_complexity_cumulative(n: int, parameters: NDArray) -> int:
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


@njit(cache=True)
def get_triggers_cumulative(n: int, variable: int, parameters: NDArray) -> int:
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
def _filter_est(est: NDArray, lst: NDArray, p: NDArray, h: NDArray, n: int, capacity: int) -> bool:
    """
    Raises the earliest starts by timetabling.

    The compulsory part of a task is ``[lst, est + p)``, where it uses ``h`` units whatever its start; their sum is the
    profile. A profile above the capacity is an overload. Else a task cannot overlap an instant where the profile of the
    other tasks leaves less than its height, so its earliest start moves past these instants.

    :param est: the earliest start times, raised in place
    :type est: NDArray
    :param lst: the latest start times
    :type lst: NDArray
    :param p: the durations
    :type p: NDArray
    :param h: the resource demands (heights)
    :type h: NDArray
    :param n: the number of tasks
    :type n: int
    :param capacity: the resource capacity
    :type capacity: int

    :return: False when the resource is overloaded (inconsistent), True otherwise
    :rtype: bool
    """
    # the bounds of the non-empty compulsory parts
    bounds = np.empty(2 * n, dtype=np.int64)
    bound_nb = 0
    for i in range(n):
        ect = est[i] + p[i]
        if p[i] > 0 and h[i] > 0 and lst[i] < ect:  # task i has a compulsory part [lst, ect)
            bounds[bound_nb] = lst[i]
            bounds[bound_nb + 1] = ect
            bound_nb += 2
    if bound_nb == 0:
        return True  # no compulsory part: nothing to filter
    sorted_bounds = np.sort(bounds[:bound_nb])
    # the segments [seg_start, seg_end) of the profile
    seg_start = np.empty(bound_nb, dtype=np.int64)
    seg_end = np.empty(bound_nb, dtype=np.int64)
    seg_nb = 0
    for idx in range(1, bound_nb):
        if sorted_bounds[idx] != sorted_bounds[idx - 1]:
            seg_start[seg_nb] = sorted_bounds[idx - 1]
            seg_end[seg_nb] = sorted_bounds[idx]
            seg_nb += 1
    # the height of each segment: the demands of the compulsory parts that cover it
    seg_height = np.zeros(seg_nb, dtype=np.int64)
    for s in range(seg_nb):
        a = seg_start[s]
        b = seg_end[s]
        total = 0
        for j in range(n):
            if p[j] > 0 and h[j] > 0 and lst[j] <= a and est[j] + p[j] >= b:  # the compulsory part of j covers [a, b)
                total += h[j]
        if total > capacity:
            return False  # overload
        seg_height[s] = total
    # push each task past the segments where it does not fit
    for i in range(n):
        if h[i] == 0 or p[i] == 0:
            continue
        ect = est[i] + p[i]
        i_has_cp = lst[i] < ect
        tau = est[i]
        for s in range(seg_nb):
            if seg_end[s] <= tau:
                continue
            if seg_start[s] >= tau + p[i]:  # the segment starts after the placement window
                break
            height_without_i = seg_height[s]
            if i_has_cp and lst[i] <= seg_start[s] and ect >= seg_end[s]:  # this segment includes i
                height_without_i -= h[i]
            if height_without_i > capacity - h[i]:  # task i cannot overlap this segment
                tau = seg_end[s]
        est[i] = tau
    return True


@njit(cache=True)
def _filter_energetic(est: NDArray, lst: NDArray, p: NDArray, h: NDArray, n: int, capacity: int) -> bool:
    """
    Filters the two start bounds by energetic reasoning.

    Over ``[t1, t2)`` a task uses at least ``h * max(0, min(t2 - t1, p, ect - t1, t2 - lst))``. When the sum is above
    ``capacity * (t2 - t1)``, the interval is overloaded. Else, with ``avail`` the energy left for a task, a task that
    uses more than ``avail`` when started at ``est`` gets the earliest start ``t2 - avail // h``, and the latest start
    ``t1 + avail // h - p`` on the other side.

    Each deduction is sound for any interval. The intervals are the standard ``O(n^2)`` set of pairs: strong, but not
    complete.

    :param est: the earliest start times, raised in place
    :type est: NDArray
    :param lst: the latest start times, lowered in place
    :type lst: NDArray
    :param p: the durations
    :type p: NDArray
    :param h: the resource demands (heights)
    :type h: NDArray
    :param n: the number of tasks
    :type n: int
    :param capacity: the resource capacity
    :type capacity: int

    :return: False when an interval is overloaded (inconsistent), True otherwise
    :rtype: bool
    """
    lefts = np.empty(3 * n, dtype=np.int64)
    rights = np.empty(3 * n, dtype=np.int64)
    for i in range(n):
        lefts[3 * i] = est[i]
        lefts[3 * i + 1] = lst[i]
        lefts[3 * i + 2] = est[i] + p[i]
        rights[3 * i] = est[i] + p[i]
        rights[3 * i + 1] = lst[i] + p[i]
        rights[3 * i + 2] = lst[i]
    lefts = np.sort(lefts)
    rights = np.sort(rights)
    new_est = est.copy()
    new_lst = lst.copy()
    # A task moves on an interval only when h[i] * (intersection - work_i) > slack. The intersection is at most p[i], so
    # no task moves on an interval whose slack is at least the largest h * p: skip the tasks there. On nside, energetic
    # reasoning took half of the time and never pruned.
    max_hp = 0
    for i in range(n):
        if p[i] > 0 and h[i] > 0:
            max_hp = max(max_hp, h[i] * p[i])
    for li in range(3 * n):
        if li > 0 and lefts[li] == lefts[li - 1]:
            continue
        t1 = lefts[li]
        for ri in range(3 * n):
            if ri > 0 and rights[ri] == rights[ri - 1]:
                continue
            t2 = rights[ri]
            if t2 <= t1:
                continue
            length = t2 - t1
            cap_energy = capacity * length
            # the minimum energy of all the tasks over [t1, t2)
            energy = 0
            for j in range(n):
                if p[j] > 0 and h[j] > 0:
                    work = length
                    work = min(work, p[j])
                    left = est[j] + p[j] - t1
                    work = min(work, left)
                    right = t2 - lst[j]
                    work = min(work, right)
                    if work > 0:
                        energy += h[j] * work
            if energy > cap_energy:
                return False  # overload
            if cap_energy - energy >= max_hp:
                continue
            for i in range(n):
                if h[i] == 0 or p[i] == 0:
                    continue
                work_i = length
                work_i = min(work_i, p[i])
                left = est[i] + p[i] - t1
                work_i = min(work_i, left)
                right = t2 - lst[i]
                work_i = min(work_i, right)
                work_i = max(work_i, 0)
                avail = cap_energy - (energy - h[i] * work_i)  # the energy that this interval leaves for task i
                if avail < 0:
                    continue
                slack = avail // h[i]
                # raise the earliest start when task i, shifted left, does not fit
                left_intersection = min(est[i] + p[i], t2) - max(est[i], t1)
                if left_intersection > 0 and h[i] * left_intersection > avail:
                    raised = t2 - slack
                    new_est[i] = max(new_est[i], raised)
                # lower the latest start when task i, shifted right, does not fit
                right_intersection = min(lst[i] + p[i], t2) - max(lst[i], t1)
                if right_intersection > 0 and h[i] * right_intersection > avail:
                    lowered = t1 + slack - p[i]
                    new_lst[i] = min(new_lst[i], lowered)
    for i in range(n):
        est[i] = new_est[i]
        lst[i] = new_lst[i]
    return True


@njit(cache=True)
def _filter_starts(est: NDArray, lst: NDArray, p: NDArray, h: NDArray, n: int, capacity: int) -> bool:
    """
    Runs timetabling and energetic reasoning on the start bounds until a sweep changes nothing.

    Neither rule is idempotent, so a sweep is not a fixpoint: the propagator is declared non-idempotent, and the engine
    calls it again after a change.

    :param est: the earliest start times, raised in place
    :type est: NDArray
    :param lst: the latest start times, lowered in place
    :type lst: NDArray
    :param p: the durations (for a variable-duration task, its minimum, which is sound for the compulsory part)
    :type p: NDArray
    :param h: the resource demands (heights)
    :type h: NDArray
    :param n: the number of tasks
    :type n: int
    :param capacity: the resource capacity
    :type capacity: int

    :return: False when the resource is overloaded (inconsistent), True otherwise
    :rtype: bool
    """
    mest = np.empty(n, dtype=np.int64)
    mlst = np.empty(n, dtype=np.int64)
    if not _filter_est(est, lst, p, h, n, capacity):
        return False
    # lower the latest starts: mirror the time (s becomes -(s + p)) and use the same filter
    for i in range(n):
        mest[i] = -(lst[i] + p[i])
        mlst[i] = -(est[i] + p[i])
    if not _filter_est(mest, mlst, p, h, n, capacity):
        return False
    for i in range(n):
        lst[i] = -mest[i] - p[i]
    if not _filter_energetic(est, lst, p, h, n, capacity):
        return False
    for i in range(n):
        if est[i] > lst[i]:  # the start window is empty
            return False
    return True


def is_vacuous_cumulative(n: int, parameters: Sequence[int], domains: Sequence[tuple[int, int]]) -> bool:
    """
    Returns whether the parameters make the constraint vacuous, whatever the domains.

    A capacity that covers the sum of all the demands can never be exceeded. Tasks of zero duration use no instant, so
    they need only a non-negative capacity.

    :param n: the number of variables, one start per task
    :type n: int
    :param parameters: the durations, then the demands, then the capacity
    :type parameters: Sequence[int]
    :param domains: the initial domains, unused here
    :type domains: Sequence[tuple[int, int]]

    :return: True when no assignment can violate the constraint
    :rtype: bool
    """
    capacity = parameters[2 * n]
    if sum(parameters[n : 2 * n]) <= capacity:
        return True
    return capacity >= 0 and all(parameters[i] == 0 for i in range(n))


@njit(cache=True)
def compute_domains_cumulative(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the cumulative constraint: tasks with start times ``domains``, constant durations and constant demands;
    at no instant can the tasks in progress use more than the capacity.

    Timetabling and energetic reasoning (see :func:`_filter_starts`) are incomplete, so the propagator can stay
    consistent on an infeasible instance.

    ``parameters = [p_0, ..., p_{n-1}, h_0, ..., h_{n-1}, capacity]``.

    :param domains: the domains of the start-time variables, one per task
    :type domains: NDArray
    :param parameters: the durations, the demands and the capacity, as described above
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains)
    if n == 0:
        return PROP_ENTAILMENT
    capacity = parameters[2 * n]
    est = np.empty(n, dtype=np.int64)
    lst = np.empty(n, dtype=np.int64)
    p = np.empty(n, dtype=np.int64)
    h = np.empty(n, dtype=np.int64)
    for i in range(n):
        est[i] = domains[i, DOMAIN_MIN]
        lst[i] = domains[i, DOMAIN_MAX]
        p[i] = parameters[i]
        h[i] = parameters[n + i]
        if h[i] > capacity and p[i] > 0:
            return PROP_INCONSISTENCY  # one task is above the capacity
    if not _filter_starts(est, lst, p, h, n, capacity):
        return PROP_INCONSISTENCY
    ground_nb = 0
    for i in range(n):
        domains[i, DOMAIN_MIN] = max(domains[i, DOMAIN_MIN], est[i])
        domains[i, DOMAIN_MAX] = min(domains[i, DOMAIN_MAX], lst[i])
        if domains[i, DOMAIN_MIN] > domains[i, DOMAIN_MAX]:
            return PROP_INCONSISTENCY
        if domains[i, DOMAIN_MIN] == domains[i, DOMAIN_MAX]:
            ground_nb += 1
    # all the starts are fixed and the profile fits
    if ground_nb == n:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


def get_complexity_cumulative_var(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the variable-duration propagator as an int.

    :param n: the number of variables (starts and durations)
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    tasks = n // 2
    return tasks * tasks * tasks


@njit(cache=True)
def get_triggers_cumulative_var(n: int, variable: int, parameters: NDArray) -> int:
    """
    Triggered whenever a start bound or a duration bound changes (a rising duration minimum grows a
    compulsory part).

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


def is_vacuous_cumulative_var(n: int, parameters: Sequence[int], domains: Sequence[tuple[int, int]]) -> bool:
    """
    Returns whether the parameters make the variable-duration constraint vacuous, whatever the domains.

    A capacity that covers the sum of all the demands can never be exceeded. The durations are variables, so zero
    durations are not tested.

    :param n: the number of variables, one start and one duration per task
    :type n: int
    :param parameters: the demands, then the capacity
    :type parameters: Sequence[int]
    :param domains: the initial domains, unused here
    :type domains: Sequence[tuple[int, int]]

    :return: True when no assignment can violate the constraint
    :rtype: bool
    """
    tasks = n // 2
    return sum(parameters[:tasks]) <= parameters[tasks]


@njit(cache=True)
def compute_domains_cumulative_var(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the cumulative constraint with variable durations, constant demands and a constant capacity.

    The first ``n`` domains are the starts, the next ``n`` the durations; ``parameters = [h_0, ..., h_{n-1},
    capacity]``. The reasoning uses the minimum durations, which is sound, and filters only the starts. With all the
    starts and durations fixed, the check is exact.

    :param domains: the domains of the start variables then the duration variables
    :type domains: NDArray
    :param parameters: the demands then the capacity
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains) // 2
    if n == 0:
        return PROP_ENTAILMENT
    capacity = parameters[n]
    est = np.empty(n, dtype=np.int64)
    lst = np.empty(n, dtype=np.int64)
    p = np.empty(n, dtype=np.int64)
    h = np.empty(n, dtype=np.int64)
    for i in range(n):
        est[i] = domains[i, DOMAIN_MIN]
        lst[i] = domains[i, DOMAIN_MAX]
        p[i] = domains[n + i, DOMAIN_MIN]  # the minimum duration: a lower bound of the compulsory part
        h[i] = parameters[i]
        if h[i] > capacity and p[i] > 0:
            return PROP_INCONSISTENCY  # one task is above the capacity
    if not _filter_starts(est, lst, p, h, n, capacity):
        return PROP_INCONSISTENCY
    for i in range(n):
        domains[i, DOMAIN_MIN] = max(domains[i, DOMAIN_MIN], est[i])
        domains[i, DOMAIN_MAX] = min(domains[i, DOMAIN_MAX], lst[i])
        if domains[i, DOMAIN_MIN] > domains[i, DOMAIN_MAX]:
            return PROP_INCONSISTENCY
    ground_nb = 0
    for i in range(2 * n):
        if domains[i, DOMAIN_MIN] == domains[i, DOMAIN_MAX]:
            ground_nb += 1
    # entailed only when all the starts and durations are fixed: a free duration can change the profile
    if ground_nb == 2 * n:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY
