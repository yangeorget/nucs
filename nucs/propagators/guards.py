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
the guards accept can make a call useful. Two forms are easy to prove:

- a fact on the constraint alone, which is true in each node;
- a guard that implies that x is not bound, when only a bound variable can make the propagator filter. When the other
  variables become bound, their events make a call, and this call writes the guard of x again.

Write the guards only in a call that changes nothing (PROP_CONSISTENCY). PropagatorTest.assert_guards_are_sound checks
the rule by brute force.
"""

from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN

# The first cell of a guard is stored with its sign bit inverted: a zero cell then reads as the smallest int32, no x_min
# is below it, and a new state block accepts no change.
GUARD_BIAS = -(1 << 31)


@njit(cache=True, inline="always")
def write_guard(prop_state: NDArray, var_nb: int, var_idx: int, below: int, above: int) -> None:
    """
    Writes the guard of a variable: no call while x_min < below and x_max > above.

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
    prop_state[cell] = below ^ GUARD_BIAS
    prop_state[cell + 1] = above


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
