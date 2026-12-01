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
The explanations of the propagators, for lazy clause generation (design/proposals/lcg.md, 4.3).

An explain function tells why a propagator call set a literal, or failed. It gets the bounds that the call read, and
writes a set of literals that were true in these bounds and that are sufficient for the same deduction: in each state
inside the box of these literals, the constraint forces the literal, or has no solution.

The literal to explain is on the variable at index var_idx of the propagator. When the propagator has a variable more
than once, var_idx is the index of the copy that the call narrowed, so that the explanation can use the role of that
copy in the constraint.

A row of the explanation is [EXPLAIN_VAR_IDX, EXPLAIN_SIDE, EXPLAIN_VALUE]: the literal [x >= value] for DOMAIN_MIN,
or [x <= value] for DOMAIN_MAX, on the variable x at index EXPLAIN_VAR_IDX of the propagator. An explanation has at
most one row for each bound of each variable, so the caller gives an out array of 2 * n rows for n variables.

The literals that are true at the root need no row, but an explain function can write them: the solver removes them.
"""

from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN

# The columns of a row of an explanation.
EXPLAIN_VAR_IDX = 0  # the variable of the literal, as an index into the variables of the propagator
EXPLAIN_SIDE = 1  # DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
EXPLAIN_VALUE = 2  # the value of the literal
EXPLAIN_WIDTH = 3


@njit(cache=True)
def explain_naive(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, with the bounds of all the variables of the propagator: the fallback
    explanation of the propagators that give no explain function.

    It is correct for each sound propagator. The propagator removed no solution of its constraint from the box
    domains, so in each state inside that box, the constraint forces the same literal, or has no solution. It needs
    no monotonicity and no idempotence. It is only long: the solver removes the literals that are true at the root.

    :param domains: the bounds of the variables of the propagator when the call read them
    :type domains: NDArray
    :param parameters: the parameters of the propagator, unused here
    :type parameters: NDArray
    :param var_idx: the variable of the literal, as an index into the variables of the propagator, -1 for a failure,
                    unused here
    :type var_idx: int
    :param side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value], unused here
    :type side: int
    :param value: the value of the literal, unused here
    :type value: int
    :param out: the explanation, one row [EXPLAIN_VAR_IDX, EXPLAIN_SIDE, EXPLAIN_VALUE] for each literal
    :type out: NDArray

    :return: the number of rows written in out, two for each variable
    :rtype: int
    """
    for idx in range(len(domains)):
        row = idx << 1
        out[row, EXPLAIN_VAR_IDX] = idx
        out[row, EXPLAIN_SIDE] = DOMAIN_MIN
        out[row, EXPLAIN_VALUE] = domains[idx, DOMAIN_MIN]
        out[row | 1, EXPLAIN_VAR_IDX] = idx
        out[row | 1, EXPLAIN_SIDE] = DOMAIN_MAX
        out[row | 1, EXPLAIN_VALUE] = domains[idx, DOMAIN_MAX]
    return len(domains) << 1


@njit(cache=True, inline="always")
def write_literal(out: NDArray, row: int, var_idx: int, side: int, value: int) -> int:
    """
    Writes one literal of an explanation.

    :param out: the explanation
    :type out: NDArray
    :param row: the row to write
    :type row: int
    :param var_idx: the variable of the literal, as an index into the variables of the propagator
    :type var_idx: int
    :param side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int

    :return: the next row
    :rtype: int
    """
    out[row, EXPLAIN_VAR_IDX] = var_idx
    out[row, EXPLAIN_SIDE] = side
    out[row, EXPLAIN_VALUE] = value
    return row + 1


@njit(cache=True, inline="always")
def explain_reified_eq_c(domains: NDArray, c: int, b_true_means_eq: bool, var_idx: int, side: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of a reification of x = c or x != c for a constant c (design/proposals/lcg.md,
    5.1): b <-> x = c, b <-> x != c, and their half reifications, whose inferences are a part of these.

    The domains are b, then x. When b means x = c, the call fixes x to c, or fails on an x without c. When b means
    x != c, the call moves the bound of x that is c, or fails on x = c. When b is free, the call fixes b.

    :param domains: the bounds of b and x when the call read them
    :type domains: NDArray
    :param c: the constant
    :type c: int
    :param b_true_means_eq: True when b = 1 means x = c, False when b = 1 means x != c
    :type b_true_means_eq: bool
    :param var_idx: the variable of the literal, 0 for b, 1 for x, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [v >= value], DOMAIN_MAX for [v <= value]
    :type side: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    # the literals of b that mean x = c and x != c
    eq_side = DOMAIN_MIN if b_true_means_eq else DOMAIN_MAX
    eq_value = 1 if b_true_means_eq else 0
    neq_side = DOMAIN_MAX if b_true_means_eq else DOMAIN_MIN
    b_means_eq = domains[0, eq_side] == eq_value
    if var_idx == 1:
        if b_means_eq:
            return write_literal(out, 0, 0, eq_side, eq_value)
        # the bound of x that moved was c
        row = write_literal(out, 0, 0, neq_side, 1 - eq_value)
        return write_literal(out, row, 1, side, c)
    if (var_idx < 0 and b_means_eq) or (var_idx == 0 and side == neq_side):
        # x has no c
        row = write_literal(out, 0, 0, eq_side, eq_value) if var_idx < 0 else 0
        if domains[1, DOMAIN_MIN] > c:
            return write_literal(out, row, 1, DOMAIN_MIN, c + 1)
        return write_literal(out, row, 1, DOMAIN_MAX, c - 1)
    # x is c
    row = write_literal(out, 0, 0, neq_side, 1 - eq_value) if var_idx < 0 else 0
    row = write_literal(out, row, 1, DOMAIN_MIN, c)
    return write_literal(out, row, 1, DOMAIN_MAX, c)


@njit(cache=True, inline="always")
def explain_reified_eq(
    domains: NDArray, b_true_means_eq: bool, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of a reification of x = y or x != y (design/proposals/lcg.md, 5.1): b <-> x = y,
    b <-> x != y, and their half reifications, whose inferences are a part of these.

    The domains are b, x, then y. When b means x = y, the call narrows x and y to their intersection, or fails on
    two disjoint domains. When b means x != y, the call moves the bound of one variable that is the value of the
    other, fixed variable, or fails on two variables fixed to the same value. When b is free, the call fixes b.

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
