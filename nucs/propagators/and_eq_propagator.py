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
def compute_domains_and_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`\\& b_i = b_{n-1}` where for each i, b_i is a boolean variable.

    :param domains: the domains of the variables, b is an alias for domains
    :type domains: NDArray
    :param parameters: unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    x = domains[:-1]
    y = domains[-1]
    # One scan finds a false b_i, counts the undetermined b_i and keeps the last one: the cases below use only these
    # values.
    undetermined_nb = 0
    candidate_idx = -1
    for i in range(len(x)):
        if x[i, DOMAIN_MAX] == 0:  # a b_i is 0, so the conjunction is 0
            y[DOMAIN_MAX] = 0
            return PROP_INCONSISTENCY if y[DOMAIN_MIN] > y[DOMAIN_MAX] else PROP_ENTAILMENT
        if x[i, DOMAIN_MIN] == 0:
            undetermined_nb += 1
            candidate_idx = i
    if undetermined_nb == 0:  # all b_i are 1
        y[DOMAIN_MIN] = 1
        return PROP_INCONSISTENCY if y[DOMAIN_MIN] > y[DOMAIN_MAX] else PROP_ENTAILMENT
    if y[DOMAIN_MIN] == 1:  # the conjunction is 1, so all b_i are 1
        x[:, DOMAIN_MIN] = 1
        return PROP_ENTAILMENT
    if y[DOMAIN_MAX] == 0 and undetermined_nb == 1:  # the conjunction is 0 with one undetermined b_i
        x[candidate_idx, DOMAIN_MAX] = 0
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY
