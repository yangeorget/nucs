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
# Copyright 2024-2027 - Yan Georget
###############################################################################
from collections.abc import Sequence

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.propagators.cumulative_energy_propagator import filter_energy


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
    if filter_energy(est, lst, p, h, n, capacity) < 0:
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
    bound_nb = 0
    for i in range(n):
        est[i] = domains[i, DOMAIN_MIN]
        lst[i] = domains[i, DOMAIN_MAX]
        p[i] = parameters[i]
        h[i] = parameters[n + i]
        if h[i] > capacity and p[i] > 0:
            return PROP_INCONSISTENCY  # one task is above the capacity
        if est[i] == lst[i]:
            bound_nb += 1
    if not _filter_starts(est, lst, p, h, n, capacity):
        return PROP_INCONSISTENCY
    for i in range(n):
        domains[i, DOMAIN_MIN] = max(domains[i, DOMAIN_MIN], est[i])
        domains[i, DOMAIN_MAX] = min(domains[i, DOMAIN_MAX], lst[i])
        if domains[i, DOMAIN_MIN] > domains[i, DOMAIN_MAX]:
            return PROP_INCONSISTENCY
    # all the starts were fixed when the profile was made, and it fits. Two starts that this call fixed can overlap: the
    # next call finds it
    if bound_nb == n:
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
    bound_nb = 0
    for i in range(n):
        est[i] = domains[i, DOMAIN_MIN]
        lst[i] = domains[i, DOMAIN_MAX]
        p[i] = domains[n + i, DOMAIN_MIN]  # the minimum duration: a lower bound of the compulsory part
        h[i] = parameters[i]
        if h[i] > capacity and p[i] > 0:
            return PROP_INCONSISTENCY  # one task is above the capacity
        if est[i] == lst[i] and p[i] == domains[n + i, DOMAIN_MAX]:
            bound_nb += 1
    if not _filter_starts(est, lst, p, h, n, capacity):
        return PROP_INCONSISTENCY
    for i in range(n):
        domains[i, DOMAIN_MIN] = max(domains[i, DOMAIN_MIN], est[i])
        domains[i, DOMAIN_MAX] = min(domains[i, DOMAIN_MAX], lst[i])
        if domains[i, DOMAIN_MIN] > domains[i, DOMAIN_MAX]:
            return PROP_INCONSISTENCY
    # entailed only when all the starts and durations were fixed when the profile was made: a free duration can change it,
    # and two starts that this call fixed can overlap
    if bound_nb == n:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY
