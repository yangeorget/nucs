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
    EVENT_MASK_MAX,
    EVENT_MASK_MIN,
    EVENT_MASK_MIN_MAX,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
    STATE_REPORT,
)
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.disjunctive_propagator import sort_by_key
from nucs.propagators.explanations import INT32_MAX, explain_naive, write_clamped_literal

# a bound that an explanation does not need: max and min replace it
NO_MIN = -(1 << 62)
NO_MAX = 1 << 62


def get_complexity_cumulative_general(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: the time complexity of the propagator
    :rtype: int
    """
    return n * n


@njit(cache=True)
def get_triggers_cumulative_general(n: int, variable: int, parameters: NDArray) -> int:
    """
    Returns the events of a variable that can make the propagator narrow a domain.

    The rules read the two bounds of the starts, but only the smallest durations and demands and the largest capacity.

    :param n: the number of variables
    :type n: int
    :param variable: the index of the variable
    :type variable: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    if variable < n // 3:
        return EVENT_MASK_MIN_MAX
    return EVENT_MASK_MIN if variable < n - 1 else EVENT_MASK_MAX


def get_state_cumulative_general(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of the state block: the change report, two permutations of the tasks, their keys and the profile.

    Nothing is trailed. Each call sorts the permutations again, from their last order, and writes the keys and the
    profile before it reads them.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: the number of trailed cells and the number of hint cells
    :rtype: tuple[int, int]
    """
    return 0, 1 + 10 * (n // 3)


def is_vacuous_cumulative_general(n: int, parameters: Sequence[int], domains: Sequence[tuple[int, int]]) -> bool:
    """
    Returns whether all the tasks can run at the same time, so the constraint is true for all values.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]
    :param domains: the domains of the starts, of the durations, of the demands, then of the capacity
    :type domains: Sequence[tuple[int, int]]

    :return: True when the smallest capacity is enough for the largest demands of the tasks that can have a duration
    :rtype: bool
    """
    task_nb = n // 3
    demand = sum(domains[2 * task_nb + i][1] for i in range(task_nb) if domains[task_nb + i][1] > 0)
    return demand <= domains[3 * task_nb][0]


@njit_no_refcount
def build_profile(domains: NDArray, n: int, work: NDArray) -> tuple[int, int]:
    """
    Builds the profile of the compulsory parts.

    The compulsory part of a task is ``[s_max, s_min + d_min)``, where it uses at least ``r_min`` units whatever its
    start.

    :param domains: the domains of the propagator
    :type domains: NDArray
    :param n: the number of tasks
    :type n: int
    :param work: 10 * n cells: the two permutations of the tasks, their keys, then the starts, the ends and the heights
        of the segments, ascending
    :type work: NDArray

    :return: the number of segments and the largest height
    :rtype: tuple[int, int]
    """
    by_lst, by_ect, lst, ect = work[:n], work[n : 2 * n], work[2 * n : 3 * n], work[3 * n : 4 * n]
    seg_start, seg_end, seg_height = work[4 * n : 6 * n], work[6 * n : 8 * n], work[8 * n :]
    if by_lst[0] == by_lst[n - 1]:  # the first call: the block has zeros
        for i in range(n):
            by_lst[i] = by_ect[i] = i
    for i in range(n):
        lst[i] = domains[i, DOMAIN_MAX]
        ect[i] = min(int(domains[i, DOMAIN_MIN]) + domains[n + i, DOMAIN_MIN], INT32_MAX)
        if domains[2 * n + i, DOMAIN_MIN] == 0 or ect[i] < lst[i]:
            ect[i] = lst[i]  # no compulsory part: an empty one
    sort_by_key(by_lst, lst, n)
    sort_by_key(by_ect, ect, n)
    seg_nb = 0
    a = 0
    height = peak = 0
    last = 0
    for b in range(n):
        end_task = by_ect[b]
        end = ect[end_task]
        if lst[end_task] == end:
            continue
        while a < n and lst[by_lst[a]] < end:
            task = by_lst[a]
            a += 1
            time = lst[task]
            if ect[task] == time:
                continue
            if time > last and height > 0:
                seg_start[seg_nb], seg_end[seg_nb], seg_height[seg_nb] = last, time, min(height, INT32_MAX)
                seg_nb += 1
            last = time
            height += domains[2 * n + task, DOMAIN_MIN]
            peak = max(peak, height)
        if end > last:
            seg_start[seg_nb], seg_end[seg_nb], seg_height[seg_nb] = last, end, min(height, INT32_MAX)
            seg_nb += 1
            last = end
        height -= domains[2 * n + end_task, DOMAIN_MIN]
    return seg_nb, peak


@njit_no_refcount
def compute_domains_cumulative_general(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the cumulative constraint with variable durations, demands and capacity.

    The filtering is timetabling: it uses the profile of the compulsory parts only. A task starts where the other parts
    leave room for its smallest duration and demand, its demand and its duration are at most the largest ones that have a
    place, and the capacity is at least the peak of the profile.

    :param domains: the domains of the starts, of the durations, of the demands, then of the capacity; the durations and
        the demands are not negative
    :type domains: NDArray
    :param parameters: the parameters, unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block: the change report, then the work arrays of build_profile
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains) // 3
    work = prop_state[STATE_REPORT + 1 :]
    free_nb = 0  # before the filtering: the profile is the one of the bounds that this call read
    for i in range(3 * n + 1):
        free_nb += domains[i, DOMAIN_MIN] != domains[i, DOMAIN_MAX]
    seg_nb, peak = build_profile(domains, n, work)
    ect, seg_start, seg_end, seg_height = work[3 * n : 4 * n], work[4 * n : 6 * n], work[6 * n : 8 * n], work[8 * n :]
    capacity = domains[3 * n]
    cmax = int(capacity[DOMAIN_MAX])
    if peak > cmax:
        return PROP_INCONSISTENCY
    changed = False
    if peak > capacity[DOMAIN_MIN]:
        capacity[DOMAIN_MIN] = peak
        changed = True
    total = 0
    for i in range(n):
        start, duration, demand = domains[i], domains[n + i], domains[2 * n + i]
        p, h = int(duration[DOMAIN_MIN]), int(demand[DOMAIN_MIN])
        if demand[DOMAIN_MAX] == 0 or duration[DOMAIN_MAX] == 0:
            continue
        if p > 0 and demand[DOMAIN_MAX] > cmax:
            if h > cmax:
                return PROP_INCONSISTENCY
            demand[DOMAIN_MAX] = cmax
            changed = True
        if peak + demand[DOMAIN_MAX] <= cmax:  # the task fits at each time
            total += demand[DOMAIN_MAX]
            continue
        cp_start, cp_end = int(work[2 * n + i]), int(ect[i])  # the part of the task in the profile
        est, lst = int(start[DOMAIN_MIN]), int(start[DOMAIN_MAX])
        first = 0  # the first segment that ends after est
        last = seg_nb
        while first < last:
            middle = (first + last) >> 1
            if seg_end[middle] > est:
                last = middle
            else:
                first = middle + 1
        if p > 0 and h > 0 and peak + h > cmax:
            s = first
            while s < seg_nb and seg_start[s] < est + p:
                if seg_height[s] + h > cmax + (h if cp_start <= seg_start[s] and seg_end[s] <= cp_end else 0):
                    est = int(seg_end[s])
                    first = s + 1
                s += 1
            if est > lst:
                return PROP_INCONSISTENCY
            s = seg_nb - 1
            while s >= 0 and seg_start[s] >= lst + p:
                s -= 1
            while s >= 0 and seg_end[s] > lst:
                if seg_height[s] + h > cmax + (h if cp_start <= seg_start[s] and seg_end[s] <= cp_end else 0):
                    lst = int(seg_start[s]) - p
                s -= 1
            if est > lst:
                return PROP_INCONSISTENCY
            if est > start[DOMAIN_MIN]:
                start[DOMAIN_MIN] = est
                changed = True
            if lst < start[DOMAIN_MAX]:
                start[DOMAIN_MAX] = lst
                changed = True
        if p > 0 and demand[DOMAIN_MAX] > h:
            # the largest demand that has a place
            height = int(demand[DOMAIN_MAX])
            while height > h:
                tau = est
                lower = h
                s = first
                while s < seg_nb and seg_start[s] < tau + p and tau <= lst:
                    if seg_end[s] > tau:
                        room = cmax - seg_height[s] + (h if cp_start <= seg_start[s] and seg_end[s] <= cp_end else 0)
                        if room < height:
                            tau = int(seg_end[s])
                            lower = max(lower, room)
                    s += 1
                if tau <= lst:
                    break
                height = lower
            if height < demand[DOMAIN_MAX]:
                demand[DOMAIN_MAX] = height
                changed = True
        if h > 0 and duration[DOMAIN_MAX] > p and peak + h > cmax:
            # the longest place
            longest, tau = 0, est
            s = first
            while s < seg_nb and tau <= lst:
                if seg_height[s] + h > cmax + (h if cp_start <= seg_start[s] and seg_end[s] <= cp_end else 0):
                    longest = max(longest, seg_start[s] - tau)
                    tau = int(seg_end[s])
                s += 1
            if tau > lst and longest < duration[DOMAIN_MAX]:
                if longest < p:
                    return PROP_INCONSISTENCY
                duration[DOMAIN_MAX] = longest
                changed = True
        if duration[DOMAIN_MAX] > 0:
            total += demand[DOMAIN_MAX]
    if free_nb == 0 or total <= capacity[DOMAIN_MIN]:
        return PROP_ENTAILMENT
    if not changed:
        prop_state[STATE_REPORT] = 0
    return PROP_CONSISTENCY


@njit(cache=True)
def explain_cumulative_general(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of cumulative_general, by the tasks that use the resource at some times.

    An overload is explained at one time. A start that moves from a to b needs times with no room that meet each start
    in a..b-1: they are at most p apart, where p is the duration. A demand or a duration has the same explanation: with
    one unit more, the task has no start. Each time needs only the tasks that leave no room together.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the parameters, unused here
    :type parameters: NDArray
    :param var_idx: the index of the variable of the literal, or -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN or DOMAIN_MAX, the bound of the literal
    :type side: int
    :param value: the value of the literal
    :type value: int
    :param out: gets the explanation, one literal per row
    :type out: NDArray

    :return: the number of rows
    :rtype: int
    """
    n = len(domains) // 3
    work = np.zeros(10 * n, dtype=np.int32)
    seg_nb, peak = build_profile(domains, n, work)
    cmax = int(domains[3 * n, DOMAIN_MAX])
    # a task can run at several times of the explanation, so its bounds are collected before the rows are written
    bounds = np.empty((3 * n + 1, 2), dtype=np.int64)
    bounds[:, DOMAIN_MIN], bounds[:, DOMAIN_MAX] = NO_MIN, NO_MAX
    i = var_idx % n if var_idx >= 0 else 0
    p, h = int(domains[n + i, DOMAIN_MIN]), int(domains[2 * n + i, DOMAIN_MIN])
    est, lst = int(domains[i, DOMAIN_MIN]), int(domains[i, DOMAIN_MAX])
    found = False
    if var_idx == 3 * n or (var_idx < 0 and peak > cmax):
        needed = int(value) if var_idx >= 0 else cmax + 1
        for s in range(seg_nb):
            if work[8 * n + s] >= needed:
                used = add_tasks(domains, n, work[4 * n + s], work[4 * n + s], -1, needed, bounds)
                if var_idx < 0:
                    bounds[3 * n, DOMAIN_MAX] = used - 1
                found = True
                break
    elif var_idx < 0:
        while not found and i < n:
            p, h = int(domains[n + i, DOMAIN_MIN]), int(domains[2 * n + i, DOMAIN_MIN])
            if p > 0 and h > cmax:
                bounds[n + i, DOMAIN_MIN], bounds[2 * n + i, DOMAIN_MIN], bounds[3 * n, DOMAIN_MAX] = 1, h, h - 1
                found = True
            elif p > 0 and h > 0:
                found = add_no_start(domains, n, work, seg_nb, i, p, h, bounds)
                if found:
                    bounds[n + i, DOMAIN_MIN], bounds[2 * n + i, DOMAIN_MIN] = p, h
                else:  # the task has a start, but the walk can have added tasks before it found this start
                    bounds[:, DOMAIN_MIN], bounds[:, DOMAIN_MAX] = NO_MIN, NO_MAX
            i += 1
    elif var_idx < n:
        if side == DOMAIN_MIN:
            found = add_late_start(domains, n, work, seg_nb, i, p, h, est, int(value), bounds)
        else:
            found = add_early_start(domains, n, work, seg_nb, i, p, h, int(value), lst, bounds)
        bounds[n + i, DOMAIN_MIN], bounds[2 * n + i, DOMAIN_MIN] = p, h
    elif var_idx < 2 * n:
        found = add_no_start(domains, n, work, seg_nb, i, int(value) + 1, h, bounds)
        bounds[2 * n + i, DOMAIN_MIN] = h
    elif value >= cmax:
        bounds[n + i, DOMAIN_MIN], bounds[3 * n, DOMAIN_MAX] = 1, value
        found = True
    else:
        found = add_no_start(domains, n, work, seg_nb, i, p, int(value) + 1, bounds)
        bounds[n + i, DOMAIN_MIN] = p
    if not found:  # no rule failed: two copies of a variable disagree
        return explain_naive(domains, parameters, var_idx, side, value, out)
    row = 0
    for k in range(3 * n + 1):
        if bounds[k, DOMAIN_MIN] != NO_MIN:
            row = write_clamped_literal(out, row, k, DOMAIN_MIN, bounds[k, DOMAIN_MIN])
        if bounds[k, DOMAIN_MAX] != NO_MAX:
            row = write_clamped_literal(out, row, k, DOMAIN_MAX, bounds[k, DOMAIN_MAX])
    return row


@njit(cache=True, inline="always")
def runs_at(domains: NDArray, n: int, i: int, time: int) -> bool:
    """
    Tells whether a task uses the resource at a time whatever its start.

    :param domains: the domains of the propagator
    :type domains: NDArray
    :param n: the number of tasks
    :type n: int
    :param i: the task
    :type i: int
    :param time: the time
    :type time: int

    :return: True when the time is in the compulsory part of the task
    :rtype: bool
    """
    return (
        domains[2 * n + i, DOMAIN_MIN] > 0
        and domains[i, DOMAIN_MAX] <= time < int(domains[i, DOMAIN_MIN]) + domains[n + i, DOMAIN_MIN]
    )


@njit(cache=True)
def add_tasks(domains: NDArray, n: int, first: int, last: int, without: int, needed: int, bounds: NDArray) -> int:
    """
    Adds to an explanation tasks that run from a time to another one, in one segment, and use enough units together.

    :param domains: the domains of the propagator
    :type domains: NDArray
    :param n: the number of tasks
    :type n: int
    :param first: the first time
    :type first: int
    :param last: the last time
    :type last: int
    :param without: the task that the explanation is about, or -1
    :type without: int
    :param needed: the number of units that the tasks must use
    :type needed: int
    :param bounds: the bounds of the explanation, NO_MIN and NO_MAX for none, updated in place
    :type bounds: NDArray

    :return: the number of units that the tasks use
    :rtype: int
    """
    kept = np.empty(n, dtype=np.bool_)
    total = 0
    for j in range(n):
        kept[j] = j != without and runs_at(domains, n, j, first)
        if kept[j]:
            total += domains[2 * n + j, DOMAIN_MIN]
    for known in (False, True):  # the first ones to go are the tasks that the explanation does not have yet
        for j in range(n):
            demand = domains[2 * n + j, DOMAIN_MIN]
            if kept[j] and (bounds[j, DOMAIN_MAX] != NO_MAX) == known and total - demand >= needed:
                kept[j] = False
                total -= demand
    for j in range(n):
        if kept[j]:
            duration = int(domains[n + j, DOMAIN_MIN])
            bounds[j, DOMAIN_MIN] = max(bounds[j, DOMAIN_MIN], last + 1 - duration)
            bounds[j, DOMAIN_MAX] = min(bounds[j, DOMAIN_MAX], first)
            bounds[n + j, DOMAIN_MIN] = duration
            bounds[2 * n + j, DOMAIN_MIN] = domains[2 * n + j, DOMAIN_MIN]
    return total


@njit(cache=True, inline="always")
def has_no_room(domains: NDArray, n: int, work: NDArray, s: int, i: int, h: int) -> bool:
    """
    Tells whether a task with a demand does not fit in a segment, without its own part of the profile.

    :param domains: the domains of the propagator
    :type domains: NDArray
    :param n: the number of tasks
    :type n: int
    :param work: the work arrays of build_profile
    :type work: NDArray
    :param s: the segment
    :type s: int
    :param i: the task
    :type i: int
    :param h: the demand, which can be larger than the one of the task in the profile
    :type h: int

    :return: True when the other tasks leave less than h units
    :rtype: bool
    """
    own = int(domains[2 * n + i, DOMAIN_MIN]) if runs_at(domains, n, i, work[4 * n + s]) else 0
    return work[8 * n + s] - own + h > domains[3 * n, DOMAIN_MAX]


@njit(cache=True)
def add_no_start(domains: NDArray, n: int, work: NDArray, seg_nb: int, i: int, p: int, h: int, bounds: NDArray) -> bool:
    """
    Adds to an explanation why a task with a duration and a demand has no start in its domain.

    :param domains: the domains of the propagator
    :type domains: NDArray
    :param n: the number of tasks
    :type n: int
    :param work: the work arrays of build_profile
    :type work: NDArray
    :param seg_nb: the number of segments
    :type seg_nb: int
    :param i: the task
    :type i: int
    :param p: the duration
    :type p: int
    :param h: the demand
    :type h: int
    :param bounds: the bounds of the explanation, updated in place
    :type bounds: NDArray

    :return: False when the task has a start
    :rtype: bool
    """
    est, lst = int(domains[i, DOMAIN_MIN]), int(domains[i, DOMAIN_MAX])
    found = add_late_start(domains, n, work, seg_nb, i, p, h, est, lst + 1, bounds)
    if found:
        # the last time with no room that meets lst also meets each start from lst to this time
        for s in range(seg_nb):
            if work[6 * n + s] > lst and has_no_room(domains, n, work, s, i, h):
                bounds[i, DOMAIN_MAX] = max(lst, int(work[4 * n + s]))
                break
    return found


@njit(cache=True)
def add_late_start(
    domains: NDArray, n: int, work: NDArray, seg_nb: int, i: int, p: int, h: int, est: int, goal: int, bounds: NDArray
) -> bool:
    """
    Adds to an explanation why a task cannot start in est..goal-1.

    The times go from goal - 1 down to est. Each one is the earliest time with no room that the last start with no
    explanation meets, so the explanation needs the weakest lower bound of the start.

    :param domains: the domains of the propagator
    :type domains: NDArray
    :param n: the number of tasks
    :type n: int
    :param work: the work arrays of build_profile
    :type work: NDArray
    :param seg_nb: the number of segments
    :type seg_nb: int
    :param i: the task
    :type i: int
    :param p: the duration
    :type p: int
    :param h: the demand
    :type h: int
    :param est: the first start to explain
    :type est: int
    :param goal: the start after the last one to explain
    :type goal: int
    :param bounds: the bounds of the explanation, updated in place
    :type bounds: NDArray

    :return: False when one of these starts meets no such time
    :rtype: bool
    """
    capacity = int(domains[3 * n, DOMAIN_MAX])
    used = NO_MAX
    start = goal - 1  # the last start with no explanation
    s, full = seg_nb - 1, -1
    while start >= est:
        while s >= 0 and work[6 * n + s] > start:
            if has_no_room(domains, n, work, s, i, h):
                full = s
            s -= 1
        if full < 0:
            return False
        last = max(start, int(work[4 * n + full]))
        if last >= start + p:
            return False
        # the same tasks run in the whole segment: they explain the times last, last - p, ... that it contains
        first = last - (last - max(int(work[4 * n + full]), est)) // p * p
        used = min(used, h + add_tasks(domains, n, first, last, i, capacity + 1 - h, bounds))
        start = first - p
    bounds[i, DOMAIN_MIN] = start + 1
    bounds[3 * n, DOMAIN_MAX] = used - 1
    return True


@njit(cache=True)
def add_early_start(
    domains: NDArray, n: int, work: NDArray, seg_nb: int, i: int, p: int, h: int, goal: int, lst: int, bounds: NDArray
) -> bool:
    """
    Adds to an explanation why a task cannot start in goal+1..lst: the mirror of add_late_start.

    :param domains: the domains of the propagator
    :type domains: NDArray
    :param n: the number of tasks
    :type n: int
    :param work: the work arrays of build_profile
    :type work: NDArray
    :param seg_nb: the number of segments
    :type seg_nb: int
    :param i: the task
    :type i: int
    :param p: the duration
    :type p: int
    :param h: the demand
    :type h: int
    :param goal: the start before the first one to explain
    :type goal: int
    :param lst: the last start to explain
    :type lst: int
    :param bounds: the bounds of the explanation, updated in place
    :type bounds: NDArray

    :return: False when one of these starts meets no such time
    :rtype: bool
    """
    capacity = int(domains[3 * n, DOMAIN_MAX])
    used = NO_MAX
    end = goal + p  # the last time of the task, for the first start with no explanation
    s, full = 0, -1
    while end < lst + p:
        while s < seg_nb and work[4 * n + s] <= end:
            if has_no_room(domains, n, work, s, i, h):
                full = s
            s += 1
        if full < 0:
            return False
        first = min(end, int(work[6 * n + full]) - 1)
        if first <= end - p:
            return False
        last = first + (min(int(work[6 * n + full]), lst + p) - 1 - first) // p * p
        used = min(used, h + add_tasks(domains, n, first, last, i, capacity + 1 - h, bounds))
        end = last + p
    bounds[i, DOMAIN_MAX] = end - p
    bounds[3 * n, DOMAIN_MAX] = used - 1
    return True
