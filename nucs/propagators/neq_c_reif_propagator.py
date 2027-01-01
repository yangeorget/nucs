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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.comparisons import (
    decide_eq_c,
    filter_eq_c,
    filter_neq_c,
    fix_reified,
    guard_neq_c,
    guard_undecided_eq_c,
    negate,
)
from nucs.propagators.eq_c_reif_propagator import explain_reified_eq_c


@njit_no_refcount
def compute_domains_neq_c_reif(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`b \\Leftrightarrow x \\neq c` for a constant c (``int_ne_reif`` with a constant operand).

    :param domains: the domains of the variables, b is the first domain, x the second
    :type domains: NDArray
    :param parameters: c is the first parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block: the guard of x
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    c = int(parameters[0])
    if b[DOMAIN_MIN] == 1:
        return guard_neq_c(prop_state, c, filter_neq_c(x, c))
    if b[DOMAIN_MAX] == 0:
        return filter_eq_c(x, c)
    return guard_undecided_eq_c(prop_state, x, c, fix_reified(b, negate(decide_eq_c(x, c))))


@njit(cache=True)
def explain_neq_c_reif(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of b <-> x != c, and of b -> x != c, whose inferences are a part of these.

    :param domains: the bounds of b and x when the call read them
    :type domains: NDArray
    :param parameters: c is the first parameter
    :type parameters: NDArray
    :param var_idx: the variable of the literal, 0 for b, 1 for x, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [v >= value], DOMAIN_MAX for [v <= value]
    :type side: int
    :param value: the value of the literal, unused here
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    return explain_reified_eq_c(domains, int(parameters[0]), False, var_idx, side, out)
