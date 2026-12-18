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
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)


@njit(cache=True)
def compute_domains_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x = y`.

    :param domains: the domains of the variables, x is the first domain, y the second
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
    # after the intersection, x and y have the same bounds, so the tests on x are sufficient
    if y[DOMAIN_MIN] > x[DOMAIN_MIN]:
        x[DOMAIN_MIN] = y[DOMAIN_MIN]
    elif x[DOMAIN_MIN] > y[DOMAIN_MIN]:
        y[DOMAIN_MIN] = x[DOMAIN_MIN]
    if y[DOMAIN_MAX] < x[DOMAIN_MAX]:
        x[DOMAIN_MAX] = y[DOMAIN_MAX]
    elif x[DOMAIN_MAX] < y[DOMAIN_MAX]:
        y[DOMAIN_MAX] = x[DOMAIN_MAX]
    if x[DOMAIN_MIN] > x[DOMAIN_MAX]:
        return PROP_INCONSISTENCY
    if x[DOMAIN_MIN] == x[DOMAIN_MAX]:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY
