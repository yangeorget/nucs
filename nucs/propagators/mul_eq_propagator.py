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

import numpy as np
from numba import int64, njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    EVENT_MASK_MIN_MAX,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.propagators.explanations import write_literal

# The bounds of the int32 domains: a bound widened to one of them says nothing, since every value lies between them.
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def get_complexity_mul_eq(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    return 1


@njit(cache=True)
def get_triggers_mul_eq(n: int, variable: int, parameters: NDArray) -> int:
    """
    Returns the triggers for this propagator.

    :param n: the number of variables
    :type n: int
    :param variable: the variable index
    :type variable: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    return EVENT_MASK_MIN_MAX


@njit(cache=True)
def prod_hull(xl: int, xu: int, yl: int, yu: int) -> tuple[int, int]:
    """
    Returns the (min, max) hull of x * y over [xl, xu] x [yl, yu] (the bilinear extrema are at the corners).

    :return: the lower and upper product bounds
    :rtype: Tuple[int, int]
    """
    p1 = xl * yl
    p2 = xl * yu
    p3 = xu * yl
    p4 = xu * yu
    return min(min(p1, p2), min(p3, p4)), max(max(p1, p2), max(p3, p4))


@njit(cache=True)
def div_lo(num_min: int, num_max: int, den_min: int, den_max: int) -> int:
    """
    Returns ceil(min(num / den)) over the corners of [num_min, num_max] x [den_min, den_max], for a
    denominator interval that does not contain 0. Since ceil is non-decreasing, ceil(min) = min(ceil).

    :return: the rounded-up lower quotient bound
    :rtype: int
    """
    return min(
        min(-((-num_min) // den_min), -((-num_min) // den_max)),
        min(-((-num_max) // den_min), -((-num_max) // den_max)),
    )


@njit(cache=True)
def div_hi(num_min: int, num_max: int, den_min: int, den_max: int) -> int:
    """
    Returns floor(max(num / den)) over the corners of [num_min, num_max] x [den_min, den_max], for a
    denominator interval that does not contain 0. Since floor is non-decreasing, floor(max) = max(floor).

    :return: the rounded-down upper quotient bound
    :rtype: int
    """
    return max(
        max(num_min // den_min, num_min // den_max),
        max(num_max // den_min, num_max // den_max),
    )


@njit(cache=True)
def compute_domains_mul_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x * y = z`.

    :param domains: the domains of the variables, x is the first domain, y the second, z the third
    :type domains: NDArray
    :param parameters: unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    x = domains[0]
    y = domains[1]
    z = domains[2]
    # One pass is not always a fixpoint -- z re-tightened from the narrowed factors can narrow a factor again -- so
    # the pass repeats until no bound moves, which makes the propagator idempotent. The loop is for idempotence, not
    # for speed: a one-pass version registered with idempotent=False measured within noise of this one (0.97-1.01,
    # 2026-11-02, design/proposals/lcg.md 5.2). On nside and gbac, almost no call changes a bound, so the engine
    # seldom calls the propagator back; on multiple-constant-multiplication, it calls it back often (+77% calls),
    # but a call is cheap and this propagator has a small share of the time.
    while True:
        x_min0, x_max0 = x[DOMAIN_MIN], x[DOMAIN_MAX]
        y_min0, y_max0 = y[DOMAIN_MIN], y[DOMAIN_MAX]
        z_min0, z_max0 = z[DOMAIN_MIN], z[DOMAIN_MAX]
        # int64 avoids int32 overflow of the corner products
        # z = x * y: tighten z to the hull of the four corner products
        z_lo, z_hi = prod_hull(int64(x[DOMAIN_MIN]), int64(x[DOMAIN_MAX]), int64(y[DOMAIN_MIN]), int64(y[DOMAIN_MAX]))
        if z_lo > z[DOMAIN_MAX] or z_hi < z[DOMAIN_MIN]:
            return PROP_INCONSISTENCY
        z[DOMAIN_MIN] = max(z[DOMAIN_MIN], z_lo)
        z[DOMAIN_MAX] = min(z[DOMAIN_MAX], z_hi)
        zl = int64(z[DOMAIN_MIN])
        zu = int64(z[DOMAIN_MAX])
        # x = z / y, only when 0 is not in [y] (otherwise x is unbounded)
        yl = int64(y[DOMAIN_MIN])
        yu = int64(y[DOMAIN_MAX])
        if yl > 0 or yu < 0:
            x_lo = div_lo(zl, zu, yl, yu)
            x_hi = div_hi(zl, zu, yl, yu)
            # an empty quotient (no integer in [x_lo, x_hi], e.g. z = 1 and y = -2) must fail here: written into x, the
            # crossed bounds would pass the "0 not in [x]" test below and the next division would be by zero
            if x_lo > x_hi or x_lo > x[DOMAIN_MAX] or x_hi < x[DOMAIN_MIN]:
                return PROP_INCONSISTENCY
            x[DOMAIN_MIN] = max(x[DOMAIN_MIN], x_lo)
            x[DOMAIN_MAX] = min(x[DOMAIN_MAX], x_hi)
        # y = z / x, only when 0 is not in [x]
        xl = int64(x[DOMAIN_MIN])
        xu = int64(x[DOMAIN_MAX])
        if xl > 0 or xu < 0:
            y_lo = div_lo(zl, zu, xl, xu)
            y_hi = div_hi(zl, zu, xl, xu)
            if y_lo > y_hi or y_lo > y[DOMAIN_MAX] or y_hi < y[DOMAIN_MIN]:
                return PROP_INCONSISTENCY
            y[DOMAIN_MIN] = max(y[DOMAIN_MIN], y_lo)
            y[DOMAIN_MAX] = min(y[DOMAIN_MAX], y_hi)
        # re-tighten z now that x and y may have narrowed, so z is consistent before any entailment claim
        z_lo, z_hi = prod_hull(int64(x[DOMAIN_MIN]), int64(x[DOMAIN_MAX]), int64(y[DOMAIN_MIN]), int64(y[DOMAIN_MAX]))
        if z_lo > z[DOMAIN_MAX] or z_hi < z[DOMAIN_MIN]:
            return PROP_INCONSISTENCY
        z[DOMAIN_MIN] = max(z[DOMAIN_MIN], z_lo)
        z[DOMAIN_MAX] = min(z[DOMAIN_MAX], z_hi)
        if (
            x[DOMAIN_MIN] == x_min0
            and x[DOMAIN_MAX] == x_max0
            and y[DOMAIN_MIN] == y_min0
            and y[DOMAIN_MAX] == y_max0
            and z[DOMAIN_MIN] == z_min0
            and z[DOMAIN_MAX] == z_max0
        ):
            break
    x_ground = x[DOMAIN_MIN] == x[DOMAIN_MAX]
    y_ground = y[DOMAIN_MIN] == y[DOMAIN_MAX]
    # entailed once both factors are fixed (z is now their product), or once a factor is fixed to 0 (z is 0)
    if (x_ground and y_ground) or (x_ground and x[DOMAIN_MIN] == 0) or (y_ground and y[DOMAIN_MIN] == 0):
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def mul_eq_forces(box: NDArray, work: NDArray, empty: NDArray, var_idx: int, side: int, value: int) -> bool:
    """
    Tells whether x * y = z, propagated on a box, forces a literal, or a failure.

    :param box: the bounds of x, y and z
    :type box: NDArray
    :param work: a scratch array of the shape of box, which the propagation writes
    :type work: NDArray
    :param empty: an empty array, for the parameters and the state of the propagator
    :type empty: NDArray
    :param var_idx: the variable of the literal, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [v >= value], DOMAIN_MAX for [v <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int

    :return: True when the propagation fails, or sets the literal
    :rtype: bool
    """
    work[:] = box
    if compute_domains_mul_eq(work, empty, empty) == PROP_INCONSISTENCY:
        return True
    if var_idx < 0:
        return False
    if side == DOMAIN_MIN:
        return work[var_idx, DOMAIN_MIN] >= value
    return work[var_idx, DOMAIN_MAX] <= value


@njit(cache=True)
def explain_mul_eq(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of x * y = z (design/proposals/lcg.md, 5.3) by deletion: from the six bounds
    that the call read, each bound in turn is widened to the bound of int32, and stays widened when the propagator,
    run on the box, still forces the literal. The bounds that are left are the explanation: no bound of it can be
    removed. The propagator itself is the test, so the loop inside a call needs no special case, and no explanation
    falls back to the naive one.

    :param domains: the bounds that the call read: x, y, z
    :type domains: NDArray
    :param parameters: unused
    :type parameters: NDArray
    :param var_idx: the variable of the literal, -1 for a failure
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
    box = domains.copy()
    work = np.empty_like(box)
    empty = np.empty(0, dtype=np.int32)
    for i in range(3):
        for bound_side in (DOMAIN_MIN, DOMAIN_MAX):
            bound = box[i, bound_side]
            box[i, bound_side] = INT32_MIN if bound_side == DOMAIN_MIN else INT32_MAX
            if not mul_eq_forces(box, work, empty, var_idx, side, value):
                box[i, bound_side] = bound
    row = 0
    for i in range(3):
        if box[i, DOMAIN_MIN] != INT32_MIN:
            row = write_literal(out, row, i, DOMAIN_MIN, box[i, DOMAIN_MIN])
        if box[i, DOMAIN_MAX] != INT32_MAX:
            row = write_literal(out, row, i, DOMAIN_MAX, box[i, DOMAIN_MAX])
    return row
