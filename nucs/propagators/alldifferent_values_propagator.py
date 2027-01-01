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
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.explanations import explain_naive, write_literal

STATE_MATCHING = STATE_REPORT + 1  # hint: for each variable, its value in the last matching, then the scratch

LINK_UNCHANGED, LINK_CHANGED, LINK_FAILED = range(3)  # the results of link_values


def get_state_alldifferent_values(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of the state block: the change report, the last matching, and the scratch space.

    The matching is a hint: each call checks its values before it uses them, so an old one only costs time. The scratch is
    written before it is read. So nothing is trailed.

    It also raises a ValueError when the parameters do not agree with the number of variables:
    compute_domains_alldifferent_values would read and write outside its arrays.

    :param n: the number of variables, with the 0/1 variables
    :type n: int
    :param parameters: the values
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb)
    :rtype: tuple[int, int]
    """
    value_nb = len(parameters)
    variable_nb = n // (value_nb + 1)
    if variable_nb * (value_nb + 1) != n:
        raise ValueError(
            f"alldifferent_values needs a 0/1 variable for each variable and each value: {n} variables and {value_nb} "
            f"values do not agree"
        )
    return 0, STATE_MATCHING + get_scratch_sz(variable_nb, value_nb)


@njit(cache=True, inline="always")
def get_scratch_sz(variable_nb: int, value_nb: int) -> int:
    """
    Returns the number of cells of the matching and of the scratch.

    :param variable_nb: the number of variables
    :type variable_nb: int
    :param value_nb: the number of values
    :type value_nb: int

    :return: the number of cells
    :rtype: int
    """
    return 2 * (variable_nb + value_nb) + variable_nb * (variable_nb // 32 + 1)


@njit(cache=True, inline="always")
def link_values(x: NDArray, entries: NDArray, values: NDArray) -> int:
    """
    Makes the domain of a variable and its 0/1 variables agree.

    :param x: the domain of the variable, modified in place
    :type x: NDArray
    :param entries: the domains of its 0/1 variables, one for each value, modified in place
    :type entries: NDArray
    :param values: the values, ascending
    :type values: NDArray

    :return: LINK_UNCHANGED, LINK_CHANGED, or LINK_FAILED when the variable has no value left
    :rtype: int
    """
    result = LINK_UNCHANGED
    for v in range(len(values)):
        if entries[v, DOMAIN_MIN] == 1:
            if not x[DOMAIN_MIN] <= values[v] <= x[DOMAIN_MAX]:  # also for a second entry at 1
                return LINK_FAILED
            if x[DOMAIN_MIN] < x[DOMAIN_MAX]:
                x[DOMAIN_MIN] = x[DOMAIN_MAX] = values[v]
                result = LINK_CHANGED
    first = last = -1
    for v in range(len(values)):
        if entries[v, DOMAIN_MAX] == 1:
            if x[DOMAIN_MIN] <= values[v] <= x[DOMAIN_MAX]:
                last = v
                if first < 0:
                    first = v
            else:
                entries[v, DOMAIN_MAX] = 0
                result = LINK_CHANGED
    if first < 0:
        return LINK_FAILED
    if x[DOMAIN_MIN] != values[first] or x[DOMAIN_MAX] != values[last]:
        x[DOMAIN_MIN], x[DOMAIN_MAX] = values[first], values[last]
        result = LINK_CHANGED
    if first == last and entries[first, DOMAIN_MIN] == 0:
        entries[first, DOMAIN_MIN] = 1
        result = LINK_CHANGED
    return result


@njit_no_refcount
def find_matching(entries: NDArray, matching: NDArray, owners: NDArray, queue: NDArray, previous: NDArray) -> int:
    """
    Gives a different value to each variable, from the values of the last call that are still possible. Each other
    variable looks for a free value with a breadth-first search, and moves the variables on the path.

    :param entries: the domains of the 0/1 variables, one row of values for each variable
    :type entries: NDArray
    :param matching: for each variable, the index of its value, modified in place
    :type matching: NDArray
    :param owners: for each value, the variable that has it or -1, modified in place
    :type owners: NDArray
    :param queue: the variables that the search reached, modified in place
    :type queue: NDArray
    :param previous: for each value, the variable from which the search reached it or -1, modified in place
    :type previous: NDArray

    :return: 0 when each variable has a value; else the number of variables in the queue, which have together fewer
             values than that: those that the search reached
    :rtype: int
    """
    variable_nb, value_nb = len(matching), len(owners)
    for v in range(value_nb):
        owners[v] = -1
    for i in range(variable_nb):
        v = matching[i]
        if v >= 0 and owners[v] < 0 and entries[i * value_nb + v, DOMAIN_MAX] == 1:
            owners[v] = i
        else:
            matching[i] = -1
    for root in range(variable_nb):
        if matching[root] >= 0:
            continue
        for v in range(value_nb):
            previous[v] = -1
        queue[0] = root
        head, tail, free = 0, 1, -1
        while head < tail and free < 0:
            i = queue[head]
            head += 1
            for v in range(value_nb):
                if previous[v] < 0 and entries[i * value_nb + v, DOMAIN_MAX] == 1:
                    previous[v] = i
                    if owners[v] < 0:
                        free = v
                        break
                    queue[tail] = owners[v]
                    tail += 1
        if free < 0:
            return tail
        i = -1
        while i != root:
            i = previous[free]
            owners[free] = i
            matching[i], free = free, matching[i]
    return 0


@njit(cache=True, inline="always")
def is_reached(reach: NDArray, word_nb: int, i: int, j: int) -> bool:
    """
    Returns whether variable i reaches variable j, or a free value when j is the number of variables (see fill_reach).

    :param reach: the bits of each variable
    :type reach: NDArray
    :param word_nb: the number of words of each variable
    :type word_nb: int
    :param i: a variable
    :type i: int
    :param j: a variable, or the number of variables
    :type j: int

    :return: true iff i reaches j
    :rtype: bool
    """
    return (reach[i * word_nb + (j >> 5)] >> (j & 31)) & 1 == 1


@njit_no_refcount
def fill_reach(entries: NDArray, owners: NDArray, variable_nb: int, reach: NDArray) -> None:
    """
    Writes, for each variable i, the variables that must move when i takes another value: i reaches the owner of each of
    its values, and all that this owner reaches. One more bit tells that i reaches a value that no variable has.

    :param entries: the domains of the 0/1 variables
    :type entries: NDArray
    :param owners: for each value, the variable that has it or -1
    :type owners: NDArray
    :param variable_nb: the number of variables
    :type variable_nb: int
    :param reach: the bits of each variable, in words of 32 bits, modified in place
    :type reach: NDArray
    """
    value_nb, word_nb = len(owners), variable_nb // 32 + 1
    for i in range(variable_nb):
        for w in range(word_nb):
            reach[i * word_nb + w] = 0
        for v in range(value_nb):
            if entries[i * value_nb + v, DOMAIN_MAX] == 1:
                j = owners[v] if owners[v] >= 0 else variable_nb
                reach[i * word_nb + (j >> 5)] |= np.uint32(1 << (j & 31))
    for k in range(variable_nb):
        for i in range(variable_nb):
            if is_reached(reach, word_nb, i, k):
                for w in range(word_nb):
                    reach[i * word_nb + w] |= reach[k * word_nb + w]


@njit_no_refcount
def compute_domains_alldifferent_values(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements alldifferent, with a 0/1 variable for each value of each variable: x_i != x_j for all i < j, and
    b_(i, v) = 1 iff x_i is the value number v.

    The filter is domain consistent: a 0/1 variable stays possible iff a solution has it, as in Régin's algorithm. It
    finds a maximum matching of the variables and the values. Then the variable i can take the value of j iff j can
    move: to the value of i along a chain of variables, or to a value that no variable has.

    For example, when x_0 and x_1 have only the values 1 and 3 left, x_2 cannot be 3, also when 3 is inside its domain:
    the 0/1 variable of x_2 and 3 becomes 0.

    :param domains: the domains of the variables x, then those of the 0/1 variables of x_0, of x_1, ...; those of a
                    variable are in the order of the parameters
    :type domains: NDArray
    :param parameters: the values, ascending; a variable takes no other value
    :type parameters: NDArray
    :param prop_state: this propagator's state block: the change report, the last matching, and scratch
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    value_nb = len(parameters)
    variable_nb = len(domains) // (value_nb + 1)
    entries = domains[variable_nb:]
    changed = False
    for i in range(variable_nb):
        result = link_values(domains[i], entries[i * value_nb : (i + 1) * value_nb], parameters)
        if result == LINK_FAILED:
            return PROP_INCONSISTENCY
        changed |= result == LINK_CHANGED
    queue_start = STATE_MATCHING + variable_nb + value_nb
    matching = prop_state[STATE_MATCHING : STATE_MATCHING + variable_nb]
    owners = prop_state[STATE_MATCHING + variable_nb : queue_start]
    queue = prop_state[queue_start : queue_start + variable_nb]
    previous = prop_state[queue_start + variable_nb : queue_start + variable_nb + value_nb]
    if find_matching(entries, matching, owners, queue, previous) > 0:
        return PROP_INCONSISTENCY
    reach = prop_state[queue_start + variable_nb + value_nb :].view(np.uint32)
    fill_reach(entries, owners, variable_nb, reach)
    word_nb = variable_nb // 32 + 1
    for i in range(variable_nb):
        removed = False
        for v in range(value_nb):
            j = owners[v]
            if (
                entries[i * value_nb + v, DOMAIN_MAX] == 1
                and j >= 0
                and j != i
                and not is_reached(reach, word_nb, j, i)
                and not is_reached(reach, word_nb, j, variable_nb)
            ):
                entries[i * value_nb + v, DOMAIN_MAX] = 0
                removed = True
        if removed:
            link_values(domains[i], entries[i * value_nb : (i + 1) * value_nb], parameters)
            changed = True
    if not changed:
        prop_state[STATE_REPORT] = 0
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def write_removed_values(
    domains: NDArray, values: NDArray, variable_nb: int, i: int, removed: NDArray, out: NDArray, row: int
) -> int:
    """
    Writes the literals that tell why a variable does not have some values: an entry at 1 on another value; or the entries
    at 0, and the bounds for the other values. It writes nothing for a value that is still possible.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param values: the values, ascending
    :type values: NDArray
    :param variable_nb: the number of variables
    :type variable_nb: int
    :param i: the variable
    :type i: int
    :param removed: for each value, whether the variable does not have it
    :type removed: NDArray
    :param out: the explanation
    :type out: NDArray
    :param row: the first row to write
    :type row: int

    :return: the next row
    :rtype: int
    """
    value_nb = len(values)
    first_entry = variable_nb + i * value_nb
    for v in range(value_nb):
        if domains[first_entry + v, DOMAIN_MIN] == 1 and not removed[v]:
            return write_literal(out, row, first_entry + v, DOMAIN_MIN, 1)
    below = above = -1
    for v in range(value_nb):
        if removed[v]:
            # the entry first, also for a value outside the bounds: the clauses that the solver learns are then on single
            # values. With the bounds first, they are shorter, but the free search proves almost nothing on elitserien
            if domains[first_entry + v, DOMAIN_MAX] == 0:
                row = write_literal(out, row, first_entry + v, DOMAIN_MAX, 0)
            elif values[v] < domains[i, DOMAIN_MIN]:
                below = v
            elif values[v] > domains[i, DOMAIN_MAX] and above < 0:
                above = v
    if below >= 0:
        row = write_literal(out, row, i, DOMAIN_MIN, values[below] + 1)
    if above >= 0:
        row = write_literal(out, row, i, DOMAIN_MAX, values[above] - 1)
    return row


@njit(cache=True, inline="always")
def write_empty_variable(
    domains: NDArray, values: NDArray, variable_nb: int, i: int, removed: NDArray, out: NDArray
) -> int:
    """
    Explains why a variable has no value left: an entry at 1 on a value that it cannot have, or no value at all.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param values: the values, ascending
    :type values: NDArray
    :param variable_nb: the number of variables
    :type variable_nb: int
    :param i: the variable
    :type i: int
    :param removed: an array with a cell for each value, modified in place
    :type removed: NDArray
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    first_entry = variable_nb + i * len(values)
    row = 0
    for v in range(len(values)):
        if domains[first_entry + v, DOMAIN_MIN] == 1:
            row = write_literal(out, row, first_entry + v, DOMAIN_MIN, 1)
            if domains[i, DOMAIN_MIN] > values[v]:
                return write_literal(out, 1, i, DOMAIN_MIN, values[v] + 1) if row == 1 else row
            if domains[i, DOMAIN_MAX] < values[v]:
                return write_literal(out, 1, i, DOMAIN_MAX, values[v] - 1) if row == 1 else row
            if row == 2:
                return row
    for v in range(len(values)):
        removed[v] = True
    return write_removed_values(domains, values, variable_nb, i, removed, out, 0)


@njit(cache=True)
def explain_alldifferent_values(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of alldifferent_values.

    Each literal says that a variable does not have some values. Such a value is removed in the domains that the call
    read, or some variables need it: they have together as many values as variables (a Hall set). Then the explanation
    tells why these variables have no other value. For a failure, they have fewer values than variables.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the values
    :type parameters: NDArray
    :param var_idx: the variable of the literal, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    value_nb = len(parameters)
    variable_nb = len(domains) // (value_nb + 1)
    removed = np.zeros(value_nb, dtype=np.bool_)
    box = domains.copy()
    entries = box[variable_nb:]
    for i in range(variable_nb):
        if link_values(box[i], entries[i * value_nb : (i + 1) * value_nb], parameters) == LINK_FAILED:
            return write_empty_variable(domains, parameters, variable_nb, i, removed, out)
    matching, queue = np.full(variable_nb, -1, dtype=np.int32), np.empty(variable_nb, dtype=np.int32)
    owners, previous = np.empty(value_nb, dtype=np.int32), np.empty(value_nb, dtype=np.int32)
    in_hall_set = np.zeros(variable_nb, dtype=np.bool_)
    queue_sz = find_matching(entries, matching, owners, queue, previous)
    row = 0
    if queue_sz > 0:
        for q in range(queue_sz):
            in_hall_set[queue[q]] = True
    elif var_idx < 0:
        # a 0/1 variable is there more than once (an array that is its own inverse), and the write-back of the copies failed
        return explain_naive(domains, parameters, var_idx, side, value, out)
    else:
        # the variable of the literal, and the values that the literal removes
        the_variable = var_idx if var_idx < variable_nb else (var_idx - variable_nb) // value_nb
        for v in range(value_nb):
            if var_idx < variable_nb:
                removed[v] = parameters[v] < value if side == DOMAIN_MIN else parameters[v] > value
            else:
                removed[v] = (v == (var_idx - variable_nb) % value_nb) == (side == DOMAIN_MAX)
        row = write_removed_values(domains, parameters, variable_nb, the_variable, removed, out, 0)
        word_nb = variable_nb // 32 + 1
        reach = np.empty(variable_nb * word_nb, dtype=np.uint32)
        fill_reach(entries, owners, variable_nb, reach)
        for v in range(value_nb):
            if removed[v] and entries[the_variable * value_nb + v, DOMAIN_MAX] == 1:
                in_hall_set[owners[v]] = True
                for i in range(variable_nb):
                    in_hall_set[i] |= is_reached(reach, word_nb, owners[v], i)
    # the variables of the Hall set have no other values than those that they own together
    for v in range(value_nb):
        removed[v] = owners[v] < 0 or not in_hall_set[owners[v]]
    for i in range(variable_nb):
        if in_hall_set[i]:
            row = write_removed_values(domains, parameters, variable_nb, i, removed, out, row)
    return row
