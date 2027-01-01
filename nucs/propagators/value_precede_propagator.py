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
def compute_domains_value_precede(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements value precedence: when an x_i equals t, an earlier x_j equals s; the first s comes before the first t, or
    t does not occur.

    t is forbidden up to the first position that still allows s. An interior t cannot be removed from an interval
    domain, but the violation is found when the variable is fixed to t. For the same reason, a fixed s entails the
    constraint only when no earlier position can be t.

    :param domains: the domains of the variables (the array x)
    :type domains: NDArray
    :param parameters: the parameters, s is the first parameter, t is the second parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains)
    s = parameters[0]
    t = parameters[1]
    t_in_prefix = False  # a position before i can still be t
    for i in range(n):
        lo = domains[i, DOMAIN_MIN]
        hi = domains[i, DOMAIN_MAX]
        # t is forbidden here: no s can come before it
        if lo == t and hi == t:
            return PROP_INCONSISTENCY
        if lo == t:
            lo += 1
            domains[i, DOMAIN_MIN] = lo
        elif hi == t:
            hi -= 1
            domains[i, DOMAIN_MAX] = hi
        # the first position that can hold s ends the forbidden prefix
        if lo <= s <= hi:
            if lo == s and hi == s and not t_in_prefix:  # s is fixed here, so it comes before all the later t
                return PROP_ENTAILMENT
            return PROP_CONSISTENCY
        t_in_prefix = t_in_prefix or lo < t < hi
    return PROP_CONSISTENCY
