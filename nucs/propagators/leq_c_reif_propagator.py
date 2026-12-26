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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.comparisons import clear_guards, decide_leq_c, filter_leq_c, fix_reified, guard_undecided_leq_c
from nucs.propagators.explanations import explain_naive, write_clamped_literal, write_literal


@njit_no_refcount
def compute_domains_leq_c_reif(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`b <=> x \\leq y + a_0`.

    :param domains: the domains of the variables, b is the first domain, x is the second, y is the third
    :type domains: NDArray
    :param parameters: the parameters of the propagator, a_0 is the constant added to y
    :type parameters: NDArray
    :param prop_state: this propagator's state block: the guards of x and y
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    y = domains[2]
    c = int(parameters[0])
    if b[DOMAIN_MIN] == 1:
        return clear_guards(prop_state, filter_leq_c(x, y, c))
    if b[DOMAIN_MAX] == 0:
        # x > y + c; not -c - 1: Numba keeps -c in int32, and it can overflow
        return clear_guards(prop_state, filter_leq_c(y, x, -1 - c))
    return guard_undecided_leq_c(prop_state, x, y, c, fix_reified(b, decide_leq_c(x, y, c)))


@njit(cache=True)
def explain_leq_c_reif(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal or a failure of b <-> x <= y + c and of b -> x <= y + c (design/proposals/lcg.md, 5.1).

    When b = 1, the call lowers x.max and raises y.min; when b = 0, the opposite, for x >= y + c + 1. So the side of a
    literal of x or y gives the value of b. When b is free, the call fixes b.

    :param domains: the bounds of b, x and y when the call read them
    :type domains: NDArray
    :param parameters: c is the first parameter
    :type parameters: NDArray
    :param var_idx: the variable of the literal, 0 for b, 1 for x, 2 for y, -1 for a failure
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
    if var_idx == 1:
        if side == DOMAIN_MAX:
            row = write_literal(out, 0, 0, DOMAIN_MIN, 1)
            return write_clamped_literal(out, row, 2, DOMAIN_MAX, value - c)
        row = write_literal(out, 0, 0, DOMAIN_MAX, 0)
        return write_clamped_literal(out, row, 2, DOMAIN_MIN, value - c - 1)
    if var_idx == 2:
        if side == DOMAIN_MIN:
            row = write_literal(out, 0, 0, DOMAIN_MIN, 1)
            return write_clamped_literal(out, row, 1, DOMAIN_MIN, value + c)
        row = write_literal(out, 0, 0, DOMAIN_MAX, 0)
        return write_clamped_literal(out, row, 1, DOMAIN_MAX, value + c + 1)
    if (var_idx < 0 and domains[0, DOMAIN_MIN] == 1) or (var_idx == 0 and side == DOMAIN_MAX):
        x_min = int(domains[1, DOMAIN_MIN])
        if x_min - c > domains[2, DOMAIN_MAX]:  # x <= y + c is false
            row = write_literal(out, 0, 0, DOMAIN_MIN, 1) if var_idx < 0 else 0
            row = write_literal(out, row, 1, DOMAIN_MIN, x_min)
            return write_clamped_literal(out, row, 2, DOMAIN_MAX, x_min - c - 1)
    else:
        x_max = int(domains[1, DOMAIN_MAX])
        if x_max - c <= domains[2, DOMAIN_MIN]:  # x <= y + c is true
            row = write_literal(out, 0, 0, DOMAIN_MAX, 0) if var_idx < 0 else 0
            row = write_literal(out, row, 1, DOMAIN_MAX, x_max)
            return write_clamped_literal(out, row, 2, DOMAIN_MIN, x_max - c)
    # two of b, x and y are one variable, and the write-back of the copies failed
    return explain_naive(domains, parameters, var_idx, side, value, out)
