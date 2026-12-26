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
)
from nucs.propagators.explanations import write_literal


@njit_no_refcount
def compute_domains_eq_reif(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`b <=> x = y`.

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
        return clear_guards(prop_state, filter_eq(x, y))
    if b[DOMAIN_MAX] == 0:
        return guard_neq(prop_state, x, y, filter_neq(x, y))
    return guard_undecided_eq(prop_state, x, y, fix_reified(b, decide_eq(x, y)))


@njit(cache=True, inline="always")
def explain_reified_eq(
    domains: NDArray, b_true_means_eq: bool, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal or a failure of b <-> x = y, b <-> x != y and their half reifications (design/proposals/lcg.md,
    5.1).

    The domains are b, x, then y. When b means x = y, the call intersects x and y or fails; when b means x != y, it
    moves the bound of one variable that is the value of the other, fixed variable, or fails; when b is free, it fixes
    b.

    :param domains: the bounds of b, x and y when the call read them
    :type domains: NDArray
    :param b_true_means_eq: True when b = 1 means x = y, False when b = 1 means x != y
    :type b_true_means_eq: bool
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
    # the literals of b that mean x = y and x != y
    eq_side = DOMAIN_MIN if b_true_means_eq else DOMAIN_MAX
    eq_value = 1 if b_true_means_eq else 0
    neq_side = DOMAIN_MAX if b_true_means_eq else DOMAIN_MIN
    b_means_eq = domains[0, eq_side] == eq_value
    if var_idx > 0:
        other = 3 - var_idx
        if b_means_eq:
            row = write_literal(out, 0, 0, eq_side, eq_value)
            return write_literal(out, row, other, side, value)
        # the bound that moved was the value of the other variable
        fixed = value - 1 if side == DOMAIN_MIN else value + 1
        row = write_literal(out, 0, 0, neq_side, 1 - eq_value)
        row = write_literal(out, row, other, DOMAIN_MIN, fixed)
        row = write_literal(out, row, other, DOMAIN_MAX, fixed)
        return write_literal(out, row, var_idx, side, fixed)
    if (var_idx < 0 and b_means_eq) or (var_idx == 0 and side == neq_side):
        # x and y are disjoint
        row = write_literal(out, 0, 0, eq_side, eq_value) if var_idx < 0 else 0
        if domains[1, DOMAIN_MAX] < domains[2, DOMAIN_MIN]:
            row = write_literal(out, row, 1, DOMAIN_MAX, domains[1, DOMAIN_MAX])
            return write_literal(out, row, 2, DOMAIN_MIN, domains[1, DOMAIN_MAX] + 1)
        row = write_literal(out, row, 2, DOMAIN_MAX, domains[2, DOMAIN_MAX])
        return write_literal(out, row, 1, DOMAIN_MIN, domains[2, DOMAIN_MAX] + 1)
    # x and y are fixed to the same value
    fixed = domains[1, DOMAIN_MIN]
    row = write_literal(out, 0, 0, neq_side, 1 - eq_value) if var_idx < 0 else 0
    row = write_literal(out, row, 1, DOMAIN_MIN, fixed)
    row = write_literal(out, row, 1, DOMAIN_MAX, fixed)
    row = write_literal(out, row, 2, DOMAIN_MIN, fixed)
    return write_literal(out, row, 2, DOMAIN_MAX, fixed)


@njit(cache=True)
def explain_eq_reif(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of b <-> x = y, and of b -> x = y, whose inferences are a part of these.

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
    return explain_reified_eq(domains, True, var_idx, side, value, out)
