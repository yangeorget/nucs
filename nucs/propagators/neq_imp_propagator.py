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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_ENTAILMENT
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.comparisons import decide_eq, filter_neq, fix_implying, guard_neq, guard_undecided_eq, negate


@njit_no_refcount
def compute_domains_neq_imp(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the half reification :math:`b \\rightarrow x \\neq y`.

    It enforces x != y when b is true, and b false when x = y is forced; it never forces b true or makes x and y equal.

    :param domains: the domains of the variables, b is the first domain, x the second, y the third
    :type domains: NDArray
    :param parameters: unused
    :type parameters: NDArray
    :param prop_state: this propagator's state block: the guards of x and y
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    y = domains[2]
    if b[DOMAIN_MAX] == 0:  # the implication is true
        return PROP_ENTAILMENT
    if b[DOMAIN_MIN] == 1:
        return guard_neq(prop_state, x, y, filter_neq(x, y))
    return guard_undecided_eq(prop_state, x, y, fix_implying(b, negate(decide_eq(x, y))))
