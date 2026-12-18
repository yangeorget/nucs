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
def compute_domains_strictly_increasing(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x_i < x_{i+1}` for all i.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains)
    # each x_i is above the minimum of its predecessor
    for i in range(1, n):
        domains[i][DOMAIN_MIN] = max(domains[i][DOMAIN_MIN], domains[i - 1][DOMAIN_MIN] + 1)
    # each x_i is below the maximum of its successor
    for i in range(n - 2, -1, -1):
        domains[i][DOMAIN_MAX] = min(domains[i][DOMAIN_MAX], domains[i + 1][DOMAIN_MAX] - 1)
    # entailed when each pair is already strictly ordered
    entailed = True
    for i in range(n):
        if domains[i][DOMAIN_MIN] > domains[i][DOMAIN_MAX]:
            return PROP_INCONSISTENCY
        if i < n - 1 and domains[i][DOMAIN_MAX] >= domains[i + 1][DOMAIN_MIN]:
            entailed = False
    return PROP_ENTAILMENT if entailed else PROP_CONSISTENCY
