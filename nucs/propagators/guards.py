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
"""
The guards of a propagator: they tell the engine which changes of a variable need no call.

A guard is a pair of cells for one variable x of the propagator. It says: while x_min < below and x_max > above, a change
of x needs no call, because the call would change nothing. update_propagators reads it and does not put the propagator
in the queue. Chuffed, Huub and Gecode (advisors) also filter an event before the queue.

The cells are the last ones of the state block, two for each variable. The engine reserves them for a propagator that is
registered with guarded=True. They are untrailed, like a watched literal, so a guard can come from a node that the
search left. A propagator that writes guards must respect this rule: in each node, after its last call, no change that
the guards accept can make a call useful. A guard says that the domain of x still has some values, which stays true when
a backtrack makes the domain larger. So two forms are easy to prove:

- the values that the guards of one call keep, one guard for each variable, prove alone that a call changes nothing;
- a guard implies that x is not bound, when only a bound variable can make the propagator filter. When the other
  variables become bound, their events make a call, and this call writes the guard of x again.

A condition on a bound that a domain does not pass (x_max <= 3) is not of this kind: it can be false after a backtrack.
When a call changes nothing for such a reason only, clear the guards.

Write the guards only in a call that changes nothing (PROP_CONSISTENCY). PropagatorTest.assert_guards_are_sound checks
the rule by brute force.

Local guards (local_guards=True) are for a propagator whose guards depend on a domain that is not theirs: in l_i = v, the
variables of l that matter depend on the domain of i. Such a guard is correct in the node of the call and below it, but
not after a backtrack over the call. So the state block has one more trailed cell, the last one, which tells if the
guards are valid:

- the engine sets it to 0 before each call, and only then logs it in the undo trail. After a backtrack over a call, the
  guards are thus not valid, and each change makes a call;
- the propagator sets it to 1 when it has written its guards. It does this in each call that returns PROP_CONSISTENCY,
  also when the call narrowed a domain, and it uses the domains that it leaves. The guards then only have to be correct
  while the search is below this node, and the variables that they depend on must have no guard: each of their changes
  makes a call, which writes the guards again.
"""

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.propagators.explanations import INT32_MAX, INT32_MIN

# The first cell of a guard is stored with its sign bit inverted: a zero cell then reads as the smallest int32, no x_min
# is below it, and a new state block accepts no change.
GUARD_BIAS = -(1 << 31)


@njit(cache=True, inline="always")
def write_guard(prop_state: NDArray, var_nb: int, var_idx: int, below: int, above: int) -> None:
    """
    Writes the guard of a variable: no call while x_min < below and x_max > above.

    A value that is not an int32 becomes the nearest one. The guard then accepts the same changes, or fewer.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param var_nb: the number of variables of the propagator
    :type var_nb: int
    :param var_idx: the index of the variable in the variables of the propagator
    :type var_idx: int
    :param below: the value that the minimum must not reach
    :type below: int
    :param above: the value that the maximum must not reach
    :type above: int
    """
    cell = len(prop_state) - 2 * (var_nb - var_idx)
    prop_state[np.uint64(cell)] = min(max(below, INT32_MIN), INT32_MAX) ^ GUARD_BIAS
    prop_state[np.uint64(cell + 1)] = min(max(above, INT32_MIN), INT32_MAX)


@njit(cache=True, inline="always")
def clear_guard(prop_state: NDArray, var_nb: int, var_idx: int) -> None:
    """
    Clears the guard of a variable: each change makes a call.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param var_nb: the number of variables of the propagator
    :type var_nb: int
    :param var_idx: the index of the variable in the variables of the propagator
    :type var_idx: int
    """
    write_guard(prop_state, var_nb, var_idx, INT32_MIN, INT32_MAX)


@njit(cache=True, inline="always")
def guard_value(prop_state: NDArray, var_nb: int, var_idx: int, value: int) -> None:
    """
    Writes the guard of a variable that needs a call only when its domain loses a value.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param var_nb: the number of variables of the propagator
    :type var_nb: int
    :param var_idx: the index of the variable in the variables of the propagator
    :type var_idx: int
    :param value: the value, which is in the domain now
    :type value: int
    """
    write_guard(prop_state, var_nb, var_idx, value + 1, value - 1)


@njit(cache=True, inline="always")
def guard_value_and_neighbor(prop_state: NDArray, var_nb: int, var_idx: int, x: NDArray, value: int) -> None:
    """
    Writes the guard of a variable that needs a call only when its domain loses a value, or becomes this value alone.

    A guard cannot say this exactly. It says that x keeps the value and the one after it, or the one before it.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param var_nb: the number of variables of the propagator
    :type var_nb: int
    :param var_idx: the index of the variable in the variables of the propagator
    :type var_idx: int
    :param x: the domain of the variable, which is not bound
    :type x: NDArray
    :param value: the value, which is in the domain now
    :type value: int
    """
    low = value if x[DOMAIN_MAX] > value else value - 1
    write_guard(prop_state, var_nb, var_idx, low + 1, low)


@njit(cache=True, inline="always")
def guard_inner_value(prop_state: NDArray, var_nb: int, var_idx: int, value: int) -> None:
    """
    Writes the guard of a variable that needs a call only when a value of the inside of its domain becomes a bound.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param var_nb: the number of variables of the propagator
    :type var_nb: int
    :param var_idx: the index of the variable in the variables of the propagator
    :type var_idx: int
    :param value: the value, which is not a bound now
    :type value: int
    """
    write_guard(prop_state, var_nb, var_idx, value, value)


@njit(cache=True, inline="always")
def guard_unbound(prop_state: NDArray, var_nb: int, var_idx: int, x: NDArray) -> None:
    """
    Writes the guard of a variable that needs a call only when it becomes bound.

    A guard cannot say this exactly. It says that x keeps the two values in the middle of its domain, so a call can
    come too early; the call then writes a new guard, on a domain that is half as large or less.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param var_nb: the number of variables of the propagator
    :type var_nb: int
    :param var_idx: the index of the variable in the variables of the propagator
    :type var_idx: int
    :param x: the domain of the variable, which is not bound
    :type x: NDArray
    """
    middle = (int(x[DOMAIN_MIN]) + int(x[DOMAIN_MAX])) >> 1
    write_guard(prop_state, var_nb, var_idx, middle + 1, middle)


@njit(cache=True, inline="always")
def guard_nothing(prop_state: NDArray, var_nb: int, var_idx: int) -> None:
    """
    Writes the guard of a variable whose changes need no call.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param var_nb: the number of variables of the propagator
    :type var_nb: int
    :param var_idx: the index of the variable in the variables of the propagator
    :type var_idx: int
    """
    write_guard(prop_state, var_nb, var_idx, INT32_MAX, INT32_MIN)


@njit(cache=True, inline="always")
def tighten_guard(prop_state: NDArray, var_nb: int, var_idx: int, below: int, above: int) -> None:
    """
    Adds a condition to the guard of a variable: no call while the old guard holds, and x_min < below and x_max > above.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param var_nb: the number of variables of the propagator
    :type var_nb: int
    :param var_idx: the index of the variable in the variables of the propagator
    :type var_idx: int
    :param below: the value that the minimum must not reach
    :type below: int
    :param above: the value that the maximum must not reach
    :type above: int
    """
    cell = len(prop_state) - 2 * (var_nb - var_idx)
    write_guard(
        prop_state, var_nb, var_idx, min(prop_state[cell] ^ GUARD_BIAS, below), max(prop_state[cell + 1], above)
    )
