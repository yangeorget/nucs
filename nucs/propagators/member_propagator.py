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


@njit(cache=True, inline="always")
def allowed_window(x: NDArray, values: NDArray) -> tuple[int, int]:
    """
    Returns the window of the allowed values that are in the range of a variable.

    :param x: the domain of the variable
    :type x: NDArray
    :param values: the allowed values, in ascending order
    :type values: NDArray

    :return: the first and the last index of the window; the window is empty when the first is after the last
    :rtype: tuple[int, int]
    """
    lo = 0
    while lo < len(values) and values[lo] < x[DOMAIN_MIN]:
        lo += 1
    hi = len(values) - 1
    while hi >= 0 and values[hi] > x[DOMAIN_MAX]:
        hi -= 1
    return lo, hi


@njit_no_refcount
def compute_domains_member(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x \\in \\{a_0, ..., a_{n-1}\\}`.

    :param domains: the domains of the variables, x is the first (and only) domain
    :type domains: NDArray
    :param parameters: the allowed values, in strictly ascending order
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    x = domains[0]
    # Bound consistency: raise the min to the smallest allowed value in range, lower the max to the largest. The holes
    # stay.
    lo, hi = allowed_window(x, parameters)
    if lo > hi:
        return PROP_INCONSISTENCY
    new_min = parameters[lo]
    new_max = parameters[hi]
    x[DOMAIN_MIN] = max(x[DOMAIN_MIN], new_min)
    x[DOMAIN_MAX] = min(x[DOMAIN_MAX], new_max)
    # the allowed values fill the interval: the constraint always holds
    if hi - lo == new_max - new_min:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY
