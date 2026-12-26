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
from nucs.propagators.comparisons import (
    clear_guards,
    decide_eq,
    filter_eq,
    filter_neq,
    fix_reified,
    guard_neq,
    guard_undecided_eq,
    negate,
)
from nucs.propagators.eq_reif_propagator import explain_reified_eq


@njit_no_refcount
def compute_domains_neq_reif(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`b <=> x \\neq y`.

    :param domains: the domains of the variables, b is the first domain, x is the second, y is the third
    :type domains: NDArray
    :param parameters: unused
    :type parameters: NDArray
    :param prop_state: this propagator's state block: the guards of x and y
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    y = domains[2]
    if b[DOMAIN_MIN] == 1:
        return guard_neq(prop_state, x, y, filter_neq(x, y))
    if b[DOMAIN_MAX] == 0:
        return clear_guards(prop_state, filter_eq(x, y))
    return guard_undecided_eq(prop_state, x, y, fix_reified(b, negate(decide_eq(x, y))))


@njit(cache=True)
def explain_neq_reif(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of b <-> x != y, and of b -> x != y, whose inferences are a part of these.

    :param domains: the bounds of b, x and y when the call read them
    :type domains: NDArray
    :param parameters: unused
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
    return explain_reified_eq(domains, False, var_idx, side, value, out)
