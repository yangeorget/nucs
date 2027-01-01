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
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.explanations import explain_naive, write_clamped_literal, write_literal


@njit_no_refcount
def compute_domains_add_c_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x + c = y`.

    :param domains: the domains of the variables, x is the first domain, y the second
    :type domains: NDArray
    :param parameters: the constant c, parameters[0]
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency or inconsistency) as an int
    :rtype: int
    """
    x = domains[0]
    y = domains[1]
    c = int(parameters[0])
    # int: without the JIT, the sum of two int32 is an int32, and it can overflow
    new_min = max(int(y[DOMAIN_MIN]), int(x[DOMAIN_MIN]) + c)
    new_max = min(int(y[DOMAIN_MAX]), int(x[DOMAIN_MAX]) + c)
    if new_min > new_max:  # before the writes: here, the sums can pass an int32 limit
        return PROP_INCONSISTENCY
    y[DOMAIN_MIN] = new_min
    y[DOMAIN_MAX] = new_max
    # y is now in [x.min + c, x.max + c], so y - c is in the bounds of x: assign x directly, with no test
    x[DOMAIN_MIN] = new_min - c
    x[DOMAIN_MAX] = new_max - c
    if new_min == new_max:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


@njit(cache=True)
def explain_add_c_eq(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of x + c = y: the same bound of the other variable, or two disjoint domains.

    :param domains: the bounds that the call read, x is the first domain, y the second
    :type domains: NDArray
    :param parameters: the constant c, parameters[0]
    :type parameters: NDArray
    :param var_idx: the variable of the literal, 0 for x, 1 for y, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [v >= value], DOMAIN_MAX for [v <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    c = int(parameters[0])
    value = int(value)  # without the JIT, it is an int32, and the sums below can overflow
    if var_idx == 0:
        return write_clamped_literal(out, 0, 1, side, value + c)
    if var_idx == 1:
        return write_clamped_literal(out, 0, 0, side, value - c)
    x_min = int(domains[0, DOMAIN_MIN])
    if x_min + c > domains[1, DOMAIN_MAX]:  # x + c is above y
        row = write_literal(out, 0, 0, DOMAIN_MIN, x_min)
        return write_clamped_literal(out, row, 1, DOMAIN_MAX, x_min + c - 1)
    x_max = int(domains[0, DOMAIN_MAX])
    if x_max + c < domains[1, DOMAIN_MIN]:  # x + c is below y
        row = write_literal(out, 0, 0, DOMAIN_MAX, x_max)
        return write_clamped_literal(out, row, 1, DOMAIN_MIN, x_max + c + 1)
    # x and y are one variable, and the write-back of the copies failed
    return explain_naive(domains, parameters, var_idx, side, value, out)
