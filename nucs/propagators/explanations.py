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
"""
The explanations of the propagators, for lazy clause generation (design/lcg.md, 4.3).

An explain function tells why a propagator call set a literal, or failed. It gets the bounds that the call read, and
writes literals that were true in them and that are sufficient: in each state of their box, the constraint forces the
literal, or has no solution.

The literal is on the variable at index var_idx; when the propagator has a variable twice, var_idx is the copy that the
call narrowed. A row is [EXPLAIN_VAR_IDX, EXPLAIN_SIDE, EXPLAIN_VALUE], at most one per bound, so out has 2 * n rows.
The solver removes the literals that are true at the root.
"""

from collections.abc import Callable

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_INCONSISTENCY

# The columns of a row of an explanation.
EXPLAIN_VAR_IDX = 0  # the index of the variable in the variables of the propagator
EXPLAIN_SIDE = 1  # DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
EXPLAIN_VALUE = 2
EXPLAIN_WIDTH = 3

# The widest bounds, which an explanation by deletion gives to a bound that it removes.
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1

# No bound, in an explanation that is collected as one box (write_bounds): max and min replace it.
NO_MIN = -(1 << 62)
NO_MAX = 1 << 62


@njit(cache=True)
def explain_naive(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal or a failure with the bounds of all the variables: the fallback of the propagators with no
    explain function.

    It is correct for each sound propagator: in each state of the box, the constraint forces the same literal or has no
    solution. It is only long.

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
def opposite_side(side: int) -> int:
    """
    Returns the other side of a domain: the side of a literal when its variable is negated.

    :param side: DOMAIN_MIN or DOMAIN_MAX
    :type side: int

    :return: DOMAIN_MAX or DOMAIN_MIN
    :rtype: int
    """
    return DOMAIN_MAX if side == DOMAIN_MIN else DOMAIN_MIN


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
def write_clamped_literal(out: NDArray, row: int, var_idx: int, side: int, value: int) -> int:
    """
    Writes a literal whose value is a sum, and can pass an int32 limit. Such a literal is always true, and so is the
    literal of the limit.

    :param out: the explanation
    :type out: NDArray
    :param row: the row to write
    :type row: int
    :param var_idx: the index of the variable in the variables of the propagator
    :type var_idx: int
    :param side: DOMAIN_MIN for [v >= value], DOMAIN_MAX for [v <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int

    :return: the row after the written one
    :rtype: int
    """
    value = max(value, INT32_MIN) if side == DOMAIN_MIN else min(value, INT32_MAX)
    return write_literal(out, row, var_idx, side, value)


@njit(cache=True)
def write_bounds(out: NDArray, bounds: NDArray) -> int:
    """
    Writes an explanation that was collected as one box: a variable that several parts of the explanation use then has
    one literal for each side, the strongest one.

    :param out: the explanation
    :type out: NDArray
    :param bounds: the two bounds of each variable, NO_MIN and NO_MAX for a bound that the explanation does not need
    :type bounds: NDArray

    :return: the number of rows
    :rtype: int
    """
    row = 0
    for var_idx in range(len(bounds)):
        if bounds[var_idx, DOMAIN_MIN] != NO_MIN:
            row = write_clamped_literal(out, row, var_idx, DOMAIN_MIN, bounds[var_idx, DOMAIN_MIN])
        if bounds[var_idx, DOMAIN_MAX] != NO_MAX:
            row = write_clamped_literal(out, row, var_idx, DOMAIN_MAX, bounds[var_idx, DOMAIN_MAX])
    return row


@njit(cache=True, inline="always")
def explain_by_deletion(
    compute_domains_fct: Callable,
    domains: NDArray,
    parameters: NDArray,
    prop_state: NDArray,
    var_idx: int,
    side: int,
    value: int,
    out: NDArray,
) -> int:
    """
    Explains a literal or a failure by deletion: each bound in turn is widened to the int32 bound, and stays widened
    when one call of the propagator on the box still fails or sets the literal.

    The call is the test, so a literal that only a chain of rules gives needs no special case. It calls the propagator
    2n times.

    It must stay inline: compute_domains_fct is then a constant of the caller, so the call is direct, and the cache of
    the caller holds it.

    :param compute_domains_fct: the compute_domains function of the propagator, a global of the caller
    :type compute_domains_fct: Callable
    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the parameters of the propagator
    :type parameters: NDArray
    :param prop_state: a scratch state block of the propagator, which the calls write
    :type prop_state: NDArray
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
    box = domains.copy()
    work = np.empty_like(box)
    for idx in range(len(box)):
        for bound_side in (DOMAIN_MIN, DOMAIN_MAX):
            bound = box[idx, bound_side]
            box[idx, bound_side] = INT32_MIN if bound_side == DOMAIN_MIN else INT32_MAX
            work[:] = box
            if compute_domains_fct(work, parameters, prop_state) == PROP_INCONSISTENCY:
                continue
            if var_idx < 0 or (
                work[var_idx, DOMAIN_MIN] < value if side == DOMAIN_MIN else work[var_idx, DOMAIN_MAX] > value
            ):
                box[idx, bound_side] = bound
    row = 0
    for idx in range(len(box)):
        if box[idx, DOMAIN_MIN] != INT32_MIN:
            row = write_literal(out, row, idx, DOMAIN_MIN, box[idx, DOMAIN_MIN])
        if box[idx, DOMAIN_MAX] != INT32_MAX:
            row = write_literal(out, row, idx, DOMAIN_MAX, box[idx, DOMAIN_MAX])
    return row
