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
    PROP_INCONSISTENCY,
    STATE_REPORT,
)
from nucs.propagators.explanations import NO_MAX, NO_MIN, explain_naive, write_bounds

# after PATIENCE calls in a row that change nothing, the propagator skips 1 call, then 2, then 4, up to LONGEST_WAIT,
# between two calls that do the work; a call that changes something ends the wait
PATIENCE = 8
LONGEST_WAIT_LOG = 10
LONGEST_WAIT = 1 << LONGEST_WAIT_LOG

# the hint cells, after the change report
STATE_USELESS_NB = STATE_REPORT + 1  # the calls in a row that changed nothing
STATE_SKIP_NB = STATE_REPORT + 2  # the next calls to skip


def get_state_cumulative_energy(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of the state block: the change report, and the two counters of the wait.

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: the number of trailed cells and the number of hint cells
    :rtype: tuple[int, int]
    """
    return 0, 3


@njit(cache=True, inline="always")
def get_work(est: int, lst: int, p: int, t1: int, t2: int) -> int:
    """
    Returns the time that a task runs in an interval at least, whatever its start.

    :param est: the earliest start time
    :type est: int
    :param lst: the latest start time
    :type lst: int
    :param p: the duration
    :type p: int
    :param t1: the start of the interval
    :type t1: int
    :param t2: the end of the interval
    :type t2: int

    :return: the time in the interval
    :rtype: int
    """
    return max(0, min(t2 - t1, p, est + p - t1, t2 - lst))


@njit(cache=True)
def get_interval_bounds(est: NDArray, lst: NDArray, p: NDArray, h: NDArray, n: int) -> tuple[NDArray, NDArray]:
    """
    Returns the bounds of the intervals to examine: the standard O(n^2) pairs, strong but not complete.

    :param est: the earliest start times
    :type est: NDArray
    :param lst: the latest start times
    :type lst: NDArray
    :param p: the durations
    :type p: NDArray
    :param h: the demands
    :type h: NDArray
    :param n: the number of tasks
    :type n: int

    :return: the starts of the intervals and their ends, each one ascending and with no duplicate
    :rtype: tuple[NDArray, NDArray]
    """
    starts = np.empty(3 * n, dtype=np.int64)
    ends = np.empty(3 * n, dtype=np.int64)
    k = 0
    for i in range(n):
        if p[i] > 0 and h[i] > 0:
            starts[k], starts[k + 1], starts[k + 2] = est[i], lst[i], est[i] + p[i]
            ends[k], ends[k + 1], ends[k + 2] = est[i] + p[i], lst[i] + p[i], lst[i]
            k += 3
    return np.unique(starts[:k]), np.unique(ends[:k])


@njit(cache=True)
def sum_energies(
    est: NDArray, lst: NDArray, p: NDArray, h: NDArray, n: int, t1: int, ends: NDArray, first: int, energies: NDArray
) -> None:
    """
    Computes the least energy that the tasks use in the intervals with the same start.

    For a task, this energy is a function of the end of the interval: 0, then a line of slope h, then a constant. So the
    sum for all the ends is one sweep over the changes of slope: O(n log n), not O(n^2).

    :param est: the earliest start times
    :type est: NDArray
    :param lst: the latest start times
    :type lst: NDArray
    :param p: the durations
    :type p: NDArray
    :param h: the demands
    :type h: NDArray
    :param n: the number of tasks
    :type n: int
    :param t1: the start of the intervals
    :type t1: int
    :param ends: the ends of the intervals, ascending
    :type ends: NDArray
    :param first: the first end after t1
    :type first: int
    :param energies: two rows of len(ends) + 1 cells; the first one gets the energies, from the cell first
    :type energies: NDArray
    """
    constant, slope = energies[0], energies[1]
    constant[first:] = 0
    slope[first:] = 0
    after = ends[first:]
    for i in range(n):
        work = min(p[i], est[i] + p[i] - t1)
        if work <= 0:
            continue
        time = max(lst[i], t1)  # the task, as late as possible, uses [time, time + work)
        enter = first + np.searchsorted(after, time, side="right")
        leave = first + np.searchsorted(after, time + work)
        slope[enter] += h[i]
        constant[enter] -= h[i] * time
        slope[leave] -= h[i]
        constant[leave] += h[i] * (time + work)
    total_slope = total_constant = 0
    for k in range(first, len(ends)):
        total_slope += slope[k]
        total_constant += constant[k]
        constant[k] = total_slope * ends[k] + total_constant


@njit(cache=True)
def filter_energy(est: NDArray, lst: NDArray, p: NDArray, h: NDArray, n: int, capacity: int) -> int:
    """
    Filters the two start bounds by energetic reasoning.

    Over ``[t1, t2)`` a task uses at least ``h * get_work(...)``. When the sum is above ``capacity * (t2 - t1)``, the
    interval is overloaded. Else, with ``room`` the energy left for a task, a task that uses more than ``room`` when
    started at ``est`` gets the earliest start ``t2 - room // h``, and the latest start ``t1 + room // h - p`` on the
    other side.

    Each deduction is sound for any interval. All the deductions use the bounds of the call, so one interval explains each
    of them.

    When all the starts are fixed, it finds each overload: the debug mode of ``LcgSolver`` relies on it to check the
    explanations.

    :param est: the earliest start times, raised in place
    :type est: NDArray
    :param lst: the latest start times, lowered in place
    :type lst: NDArray
    :param p: the durations
    :type p: NDArray
    :param h: the demands
    :type h: NDArray
    :param n: the number of tasks
    :type n: int
    :param capacity: the capacity
    :type capacity: int

    :return: the number of tasks that moved, or -1 when an interval is overloaded
    :rtype: int
    """
    free = np.empty(n, dtype=np.int64)
    free_nb = 0
    for i in range(n):
        if p[i] > 0 and h[i] > 0 and est[i] < lst[i]:
            free[free_nb] = i
            free_nb += 1
    # A task moves on an interval only when h * (time in the interval - work) > slack, so only when h * p > slack. With
    # the largest h * p first, the tasks that cannot move are at the end, and most intervals have no other task.
    free = free[:free_nb]
    free = free[np.argsort(-h[free] * p[free])]
    new_est = est.copy()
    new_lst = lst.copy()
    starts, ends = get_interval_bounds(est, lst, p, h, n)
    energies = np.empty((2, len(ends) + 1), dtype=np.int64)
    first = 0
    for t1 in starts:
        while first < len(ends) and ends[first] <= t1:
            first += 1
        sum_energies(est, lst, p, h, n, t1, ends, first, energies)
        for k in range(first, len(ends)):
            t2 = ends[k]
            slack = capacity * (t2 - t1) - energies[0, k]
            if slack < 0:
                return -1
            for j in free:
                if h[j] * p[j] <= slack:
                    break
                work = get_work(est[j], lst[j], p[j], t1, t2)
                room = slack // h[j] + work  # the time that the interval has for task j
                if min(est[j] + p[j], t2) - max(est[j], t1) > room:  # task j, shifted left, does not fit
                    new_est[j] = max(new_est[j], t2 - room)
                if min(lst[j] + p[j], t2) - max(lst[j], t1) > room:  # task j, shifted right, does not fit
                    new_lst[j] = min(new_lst[j], t1 + room - p[j])
    moved_nb = 0
    for i in range(n):
        moved_nb += new_est[i] != est[i] or new_lst[i] != lst[i]
        est[i], lst[i] = new_est[i], new_lst[i]
    return moved_nb


@njit(cache=True)
def read_tasks(domains: NDArray, n: int) -> NDArray:
    """
    Reads the bounds that the energetic rule uses.

    :param domains: the domains of the propagator
    :type domains: NDArray
    :param n: the number of tasks
    :type n: int

    :return: four rows: the earliest starts, the latest starts, the smallest durations and the smallest demands
    :rtype: NDArray
    """
    tasks = np.empty((4, n), dtype=np.int64)
    for i in range(n):
        tasks[0, i], tasks[1, i] = domains[i, DOMAIN_MIN], domains[i, DOMAIN_MAX]
        tasks[2, i], tasks[3, i] = domains[n + i, DOMAIN_MIN], domains[2 * n + i, DOMAIN_MIN]
    return tasks


@njit(cache=True)
def compute_domains_cumulative_energy(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Adds energetic reasoning to a cumulative constraint. It has the variables of ``ALG_CUMULATIVE_GENERAL``, and filters
    the starts only.

    It does not replace ``ALG_CUMULATIVE_GENERAL``: post the two, this one with ``redundant=True``. Alone, it accepts
    wrong solutions, because it skips calls. The rule often costs more than it gives, and a few problems (packing)
    cannot do without it. So after some calls in a row that change nothing, it waits before it tries again, longer and
    longer, until a call changes something.

    :param domains: the domains of the starts, of the durations, of the demands, then of the capacity
    :type domains: NDArray
    :param parameters: the parameters, unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block: the change report, then the two counters of the wait
    :type prop_state: NDArray

    :return: the status of the propagation (consistency or inconsistency) as an int
    :rtype: int
    """
    if prop_state[STATE_SKIP_NB] > 0:
        prop_state[STATE_SKIP_NB] -= 1
        prop_state[STATE_REPORT] = 0
        return PROP_CONSISTENCY
    n = len(domains) // 3
    tasks = read_tasks(domains, n)
    est, lst = tasks[0], tasks[1]
    moved_nb = filter_energy(est, lst, tasks[2], tasks[3], n, int(domains[3 * n, DOMAIN_MAX]))
    if moved_nb == 0:
        useless_nb = min(prop_state[STATE_USELESS_NB] + 1, PATIENCE + LONGEST_WAIT_LOG)
        prop_state[STATE_USELESS_NB] = useless_nb
        if useless_nb >= PATIENCE:
            prop_state[STATE_SKIP_NB] = 1 << (useless_nb - PATIENCE)
        prop_state[STATE_REPORT] = 0
        return PROP_CONSISTENCY
    prop_state[STATE_USELESS_NB] = 0
    if moved_nb < 0:
        return PROP_INCONSISTENCY
    for i in range(n):
        if est[i] > lst[i]:
            return PROP_INCONSISTENCY
        domains[i, DOMAIN_MIN], domains[i, DOMAIN_MAX] = est[i], lst[i]
    return PROP_CONSISTENCY


@njit(cache=True)
def explain_cumulative_energy(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of cumulative_energy, by the energy that the tasks use in one interval.

    When a start window becomes empty, two intervals explain the failure: one for each bound of the start.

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
    tasks = read_tasks(domains, n)
    capacity = int(domains[3 * n, DOMAIN_MAX])
    bounds = np.empty((3 * n + 1, 2), dtype=np.int64)
    bounds[:, DOMAIN_MIN], bounds[:, DOMAIN_MAX] = NO_MIN, NO_MAX
    bounds[3 * n, DOMAIN_MAX] = capacity
    if var_idx >= 0:
        found = var_idx < n and add_move(tasks, n, capacity, var_idx, side, value, bounds)
    else:
        t1, t2, surplus = find_interval(tasks, n, capacity, -1, side, value)
        found = surplus >= 0
        if found:
            add_energy(tasks, n, t1, t2, -1, surplus, bounds)
        else:
            moved = tasks.copy()
            filter_energy(moved[0], moved[1], moved[2], moved[3], n, capacity)
            for i in range(n):
                if moved[0, i] > moved[1, i]:  # the start is at least goal and at most goal - 1
                    goal = moved[0, i]
                    found = add_move(tasks, n, capacity, i, DOMAIN_MIN, goal, bounds) and add_move(
                        tasks, n, capacity, i, DOMAIN_MAX, goal - 1, bounds
                    )
                    break
    if not found:  # no interval gives it: two copies of a variable disagree
        return explain_naive(domains, parameters, var_idx, side, value, out)
    return write_bounds(out, bounds)


@njit(cache=True)
def find_interval(tasks: NDArray, n: int, capacity: int, i: int, side: int, value: int) -> tuple[int, int, int]:
    """
    Finds the interval that explains an overload or a move with the most energy to spare.

    :param tasks: the result of read_tasks
    :type tasks: NDArray
    :param n: the number of tasks
    :type n: int
    :param capacity: the capacity
    :type capacity: int
    :param i: the task that moves, or -1 for an overload
    :type i: int
    :param side: DOMAIN_MIN when the start of the task is at least the value, DOMAIN_MAX when it is at most the value
    :type side: int
    :param value: the value
    :type value: int

    :return: the interval, and the energy that the explanation can lose; this is negative when no interval explains it
    :rtype: tuple[int, int, int]
    """
    est, lst, p, h = tasks[0], tasks[1], tasks[2], tasks[3]
    starts, ends = get_interval_bounds(est, lst, p, h, n)
    energies = np.empty((2, len(ends) + 1), dtype=np.int64)
    best = -1
    best_t1 = best_t2 = 0
    first = 0
    for t1 in starts:
        while first < len(ends) and ends[first] <= t1:
            first += 1
        sum_energies(est, lst, p, h, n, t1, ends, first, energies)
        for k in range(first, len(ends)):
            t2 = ends[k]
            surplus = energies[0, k] - capacity * (t2 - t1) - 1
            if i >= 0:
                work = get_work(est[i], lst[i], p[i], t1, t2)
                surplus += h[i] * (get_least_time(est[i], lst[i], p[i], side, value, t1, t2) - work)
            if surplus > best:
                best, best_t1, best_t2 = surplus, t1, t2
    return best_t1, best_t2, best


@njit(cache=True, inline="always")
def get_least_time(est: int, lst: int, p: int, side: int, value: int, t1: int, t2: int) -> int:
    """
    Returns the least time of a task in an interval, over the starts that a move removes.

    The time in the interval goes up, then down, when the start goes up. So the least one is at the first or the last of
    these starts.

    :param est: the earliest start time
    :type est: int
    :param lst: the latest start time
    :type lst: int
    :param p: the duration
    :type p: int
    :param side: DOMAIN_MIN when the starts before the value are removed, DOMAIN_MAX for the ones after it
    :type side: int
    :param value: the value
    :type value: int
    :param t1: the start of the interval
    :type t1: int
    :param t2: the end of the interval
    :type t2: int

    :return: the time, negative when one of these starts is out of the interval
    :rtype: int
    """
    first, last = (est, value - 1) if side == DOMAIN_MIN else (value + 1, lst)
    return min(min(first + p, t2) - max(first, t1), min(last + p, t2) - max(last, t1))


@njit(cache=True)
def add_energy(tasks: NDArray, n: int, t1: int, t2: int, without: int, surplus: int, bounds: NDArray) -> int:
    """
    Adds to an explanation the tasks that use energy in an interval.

    :param tasks: the result of read_tasks
    :type tasks: NDArray
    :param n: the number of tasks
    :type n: int
    :param t1: the start of the interval
    :type t1: int
    :param t2: the end of the interval
    :type t2: int
    :param without: the task that the explanation is about, or -1
    :type without: int
    :param surplus: the energy that the explanation can lose
    :type surplus: int
    :param bounds: the bounds of the explanation, NO_MIN and NO_MAX for none, updated in place
    :type bounds: NDArray

    :return: what is left of the surplus
    :rtype: int
    """
    est, lst, p, h = tasks[0], tasks[1], tasks[2], tasks[3]
    works = np.zeros(n, dtype=np.int64)
    for j in range(n):
        if j != without and h[j] > 0:
            works[j] = get_work(est[j], lst[j], p[j], t1, t2)
    for known in (False, True):  # the first ones to go are the tasks that the explanation does not have yet
        for j in range(n):
            if works[j] > 0 and (bounds[j, DOMAIN_MAX] != NO_MAX) == known and h[j] * works[j] <= surplus:
                surplus -= h[j] * works[j]
                works[j] = 0
    for j in range(n):
        if works[j] > 0:
            less = surplus // h[j]  # less than works[j], else the task is out: a task can use less, with weaker bounds
            surplus -= less * h[j]
            work = works[j] - less
            bounds[j, DOMAIN_MIN] = max(bounds[j, DOMAIN_MIN], t1 + work - p[j])
            bounds[j, DOMAIN_MAX] = min(bounds[j, DOMAIN_MAX], t2 - work)
            bounds[n + j, DOMAIN_MIN] = p[j]
            bounds[2 * n + j, DOMAIN_MIN] = h[j]
    return surplus


@njit(cache=True)
def add_move(tasks: NDArray, n: int, capacity: int, i: int, side: int, value: int, bounds: NDArray) -> bool:
    """
    Adds to an explanation why the start of a task is at least, or at most, a value.

    :param tasks: the result of read_tasks
    :type tasks: NDArray
    :param n: the number of tasks
    :type n: int
    :param capacity: the capacity
    :type capacity: int
    :param i: the task
    :type i: int
    :param side: DOMAIN_MIN for at least, DOMAIN_MAX for at most
    :type side: int
    :param value: the value
    :type value: int
    :param bounds: the bounds of the explanation, updated in place
    :type bounds: NDArray

    :return: False when no interval explains it
    :rtype: bool
    """
    est, lst, p, h = tasks[0, i], tasks[1, i], tasks[2, i], tasks[3, i]
    if side == DOMAIN_MIN and value <= est:  # the bound of the call gives it
        bounds[i, DOMAIN_MIN] = max(bounds[i, DOMAIN_MIN], value)
        return True
    if side == DOMAIN_MAX and value >= lst:
        bounds[i, DOMAIN_MAX] = min(bounds[i, DOMAIN_MAX], value)
        return True
    t1, t2, surplus = find_interval(tasks, n, capacity, i, side, value)
    if surplus < 0:
        return False
    surplus = add_energy(tasks, n, t1, t2, i, surplus, bounds)
    # the bound of the task can be weaker too: each start that runs this time in the interval uses too much energy
    time = get_least_time(est, lst, p, side, value, t1, t2) - surplus // h
    if side == DOMAIN_MIN:
        bounds[i, DOMAIN_MIN] = max(bounds[i, DOMAIN_MIN], t1 + time - p)
    else:
        bounds[i, DOMAIN_MAX] = min(bounds[i, DOMAIN_MAX], t2 - time)
    bounds[n + i, DOMAIN_MIN], bounds[2 * n + i, DOMAIN_MIN] = p, h
    return True
