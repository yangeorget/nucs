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
from numba import int64  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.numba_helper import njit_no_refcount


@njit_no_refcount
def compute_domains_mod_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x \\bmod y = z` with truncated division (the remainder has the sign of x), as ``int_mod`` of
    FlatZinc.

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
    # y must not be zero: trim a zero bound
    if y[DOMAIN_MIN] == 0:
        y[DOMAIN_MIN] = 1
    if y[DOMAIN_MAX] == 0:
        y[DOMAIN_MAX] = -1
    if y[DOMAIN_MIN] > y[DOMAIN_MAX]:
        return PROP_INCONSISTENCY
    if x[DOMAIN_MIN] == x[DOMAIN_MAX] and y[DOMAIN_MIN] == y[DOMAIN_MAX]:
        xi = int64(x[DOMAIN_MIN])
        yi = int64(y[DOMAIN_MIN])
        q = abs(xi) // abs(yi)
        if (xi < 0) != (yi < 0):
            q = -q
        r = xi - q * yi
        if r < z[DOMAIN_MIN] or r > z[DOMAIN_MAX]:
            return PROP_INCONSISTENCY
        z[DOMAIN_MIN] = r
        z[DOMAIN_MAX] = r
        return PROP_ENTAILMENT
    # |z| < |y| <= y_abs_max, and the remainder takes the sign of the dividend x
    y_abs_max = max(abs(int64(y[DOMAIN_MIN])), abs(int64(y[DOMAIN_MAX])))
    z_mag = y_abs_max - 1
    z_lo = 0 if x[DOMAIN_MIN] >= 0 else -z_mag  # x is not negative, so z is not negative
    z_hi = 0 if x[DOMAIN_MAX] <= 0 else z_mag  # x is not positive, so z is not positive
    z[DOMAIN_MIN] = max(z[DOMAIN_MIN], z_lo)
    z[DOMAIN_MAX] = min(z[DOMAIN_MAX], z_hi)
    if z[DOMAIN_MIN] > z[DOMAIN_MAX]:
        return PROP_INCONSISTENCY
    # |y| > |z|: when z is not 0, it bounds |y| from below
    if z[DOMAIN_MIN] > 0:
        z_abs_min = z[DOMAIN_MIN]
    elif z[DOMAIN_MAX] < 0:
        z_abs_min = -z[DOMAIN_MAX]
    else:
        z_abs_min = 0
    if z_abs_min > 0:
        need = z_abs_min + 1  # |y| >= |z| + 1
        if y[DOMAIN_MIN] > 0:
            y[DOMAIN_MIN] = max(y[DOMAIN_MIN], need)
        elif y[DOMAIN_MAX] < 0:
            y[DOMAIN_MAX] = min(y[DOMAIN_MAX], -need)
        if y[DOMAIN_MIN] > y[DOMAIN_MAX]:
            return PROP_INCONSISTENCY
    return PROP_CONSISTENCY
