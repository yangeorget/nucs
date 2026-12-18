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

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    EVENT_MASK_MIN_MAX,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)


def get_complexity_div_c_eq(n: int, parameters: NDArray) -> int:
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
def get_triggers_div_c_eq(n: int, variable: int, parameters: NDArray) -> int:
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
def _tdiv(x: int, m: int) -> int:
    """
    Returns the truncated (rounded toward zero) integer division of x by a positive divisor m.

    :param x: the dividend
    :type x: int
    :param m: the divisor, strictly positive
    :type m: int

    :return: x divided by m, rounded toward zero
    :rtype: int
    """
    if x >= 0:
        return x // m
    return -((-x) // m)


@njit(cache=True)
def compute_domains_div_c_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x \\div c = y` for a constant non-zero c, with truncated division (rounded toward zero), as
    ``int_div`` of FlatZinc.

    The quotient is monotone in x, so one pass is bound consistent: y gets the image of the bounds of x, then x the
    preimage of the bounds of y. ``x div c = -(x div |c|)`` for a negative c.

    :param domains: the domains of the variables, x is the first domain, y the second
    :type domains: NDArray
    :param parameters: the parameters, c is parameters[0]
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    x = domains[0]
    y = domains[1]
    c = int(parameters[0])
    if c == 0:  # division by zero: no value satisfies the constraint
        return PROP_INCONSISTENCY
    m = abs(c)  # x div c = -(x div m): use the positive m and change the sign for c < 0
    # _tdiv is monotone in x
    q_xmin = _tdiv(x[DOMAIN_MIN], m)
    q_xmax = _tdiv(x[DOMAIN_MAX], m)
    if c > 0:
        new_y_min = q_xmin
        new_y_max = q_xmax
    else:
        new_y_min = -q_xmax
        new_y_max = -q_xmin
    y[DOMAIN_MIN] = max(y[DOMAIN_MIN], new_y_min)
    y[DOMAIN_MAX] = min(y[DOMAIN_MAX], new_y_max)
    if y[DOMAIN_MIN] > y[DOMAIN_MAX]:
        return PROP_INCONSISTENCY
    # prune x to the preimage of the bounds of y
    if c > 0:
        ql = y[DOMAIN_MIN]
        qu = y[DOMAIN_MAX]
    else:
        ql = -y[DOMAIN_MAX]
        qu = -y[DOMAIN_MIN]
    # the smallest x with (x div m) >= ql, and the largest x with (x div m) <= qu
    new_x_min = ql * m if ql > 0 else ql * m - m + 1
    new_x_max = qu * m + m - 1 if qu >= 0 else qu * m
    x[DOMAIN_MIN] = max(x[DOMAIN_MIN], new_x_min)
    x[DOMAIN_MAX] = min(x[DOMAIN_MAX], new_x_max)
    if x[DOMAIN_MIN] > x[DOMAIN_MAX]:
        return PROP_INCONSISTENCY
    return PROP_ENTAILMENT if x[DOMAIN_MIN] == x[DOMAIN_MAX] else PROP_CONSISTENCY
