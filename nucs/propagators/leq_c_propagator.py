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
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, EVENT_MASK_MAX, EVENT_MASK_MIN
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.comparisons import filter_leq_c
from nucs.propagators.explanations import explain_naive, write_clamped_literal, write_literal


@njit(cache=True)
def get_triggers_leq_c(n: int, variable: int, parameters: NDArray) -> int:
    """
    Returns the triggers for this propagator.

    :param n: the number of variables
    :type n: int
    :param variable: the variable index
    :type variable: int
    :param parameters: the parameters
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    return EVENT_MASK_MIN if variable == 0 else EVENT_MASK_MAX


@njit_no_refcount
def compute_domains_leq_c(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x <= y + c`.

    :param domains: the domains of the variables, x is the first domain, y is the second domain
    :type domains: NDArray
    :param parameters: the parameters of the propagator, c is the first parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    return filter_leq_c(domains[0], domains[1], int(parameters[0]))


@njit(cache=True)
def explain_leq_c(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of x <= y + c: the opposite bound of the other variable is sufficient.

    :param domains: the bounds that the call read, x is the first domain, y the second
    :type domains: NDArray
    :param parameters: the parameters of the propagator, c is the first parameter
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
        return write_clamped_literal(out, 0, 1, DOMAIN_MAX, value - c)
    if var_idx == 1:
        return write_clamped_literal(out, 0, 0, DOMAIN_MIN, value + c)
    x_min = int(domains[0, DOMAIN_MIN])
    if x_min - c <= domains[1, DOMAIN_MAX]:  # x and y are one variable, and the write-back of the copies failed
        return explain_naive(domains, parameters, var_idx, side, value, out)
    row = write_literal(out, 0, 0, DOMAIN_MIN, x_min)
    return write_clamped_literal(out, row, 1, DOMAIN_MAX, x_min - c - 1)
