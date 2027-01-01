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
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, EVENT_MASK_MAX, EVENT_MASK_MIN, PROP_ENTAILMENT
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.comparisons import clear_guards, decide_leq_c, filter_leq_c, fix_implying, guard_possible_leq_c


@njit(cache=True)
def get_triggers_leq_c_imp(n: int, variable: int, parameters: NDArray) -> int:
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
    # The rules read only b_min, x_min and y_max, so b wakes when it becomes true, x when its min rises and y when its
    # max falls. The other events can only entail the constraint. Without these two wakes, rect-euler -f --no-lcg makes
    # 1.39 times more choices per second.
    return EVENT_MASK_MAX if variable == 2 else EVENT_MASK_MIN


@njit_no_refcount
def compute_domains_leq_c_imp(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the half reification :math:`b \\rightarrow x \\leq y + a_0`.

    It enforces the inequality when b is true, and b false when it is impossible; it never enforces the negation or
    forces b true.

    :param domains: the domains of the variables, b is the first domain, x the second, y the third
    :type domains: NDArray
    :param parameters: the constant a_0 added to y, parameters[0]
    :type parameters: NDArray
    :param prop_state: this propagator's state block: the guards of x and y
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    y = domains[2]
    c = int(parameters[0])
    if b[DOMAIN_MAX] == 0:  # the implication is true
        return PROP_ENTAILMENT
    if b[DOMAIN_MIN] == 1:
        return clear_guards(prop_state, filter_leq_c(x, y, c))
    return guard_possible_leq_c(prop_state, x, y, c, fix_implying(b, decide_leq_c(x, y, c)))
