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
from nucs.numba_helper import njit_no_refcount


@njit_no_refcount
def compute_domains_increasing(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x_i <= x_{i+1}` for all i.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    return _compute_domains_increasing_with_gap(domains, 0)


@njit(cache=True, inline="always")
def _compute_domains_increasing_with_gap(domains: NDArray, gap: int) -> int:
    """
    Implements :math:`x_i + gap <= x_{i+1}` for all i: increasing with a gap of 0, strictly increasing with a gap of 1.

    Inlined, so that it adds no function to load in a process.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param gap: the smallest difference between two consecutive variables
    :type gap: int

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains)
    # each x_i is at least the minimum of its predecessor plus the gap
    for i in range(1, n):
        domains[i][DOMAIN_MIN] = max(domains[i][DOMAIN_MIN], domains[i - 1][DOMAIN_MIN] + gap)
    # each x_i is at most the maximum of its successor minus the gap
    for i in range(n - 2, -1, -1):
        domains[i][DOMAIN_MAX] = min(domains[i][DOMAIN_MAX], domains[i + 1][DOMAIN_MAX] - gap)
    # entailed when each pair is already ordered with the gap
    entailed = True
    for i in range(n):
        if domains[i][DOMAIN_MIN] > domains[i][DOMAIN_MAX]:
            return PROP_INCONSISTENCY
        if i < n - 1 and domains[i][DOMAIN_MAX] > domains[i + 1][DOMAIN_MIN] - gap:
            entailed = False
    return PROP_ENTAILMENT if entailed else PROP_CONSISTENCY
