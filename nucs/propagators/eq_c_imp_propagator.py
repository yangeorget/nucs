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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_ENTAILMENT
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.comparisons import decide_eq_c, filter_eq_c, fix_implying, guard_possible_eq_c


@njit_no_refcount
def compute_domains_eq_c_imp(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the half reification :math:`b \\rightarrow x = c` for a constant c.

    It enforces x = c when b is true, and b false when x = c is impossible; it never forces b true or removes c from x.

    :param domains: the domains of the variables, b is the first domain, x the second
    :type domains: NDArray
    :param parameters: c is the first parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block: the guard of x
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    c = int(parameters[0])
    if b[DOMAIN_MAX] == 0:  # the implication is true
        return PROP_ENTAILMENT
    if b[DOMAIN_MIN] == 1:
        return filter_eq_c(x, c)
    return guard_possible_eq_c(prop_state, c, fix_implying(b, decide_eq_c(x, c)))
