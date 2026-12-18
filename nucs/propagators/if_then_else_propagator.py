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
    EVENT_MASK_MIN_MAX,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)


def get_complexity_if_then_else(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables (2 * branches + 1)
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    return n * n


@njit(cache=True)
def get_triggers_if_then_else(n: int, variable: int, parameters: NDArray) -> int:
    """
    This propagator is triggered whenever any bound changes.

    :param n: the number of variables
    :type n: int
    :param variable: the variable index, unused here
    :type variable: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    return EVENT_MASK_MIN_MAX


@njit(cache=True)
def compute_domains_if_then_else(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements y = x[k], where k is the first index with c[k] true (the MiniZinc else branch has a true condition;
    when all the conditions are false, y is free, as in the standard decomposition).

    The variables are the b conditions c (0/1), the b values x, then y; the values are any integers.

    Branch k is a candidate when c[k] can hold, each earlier condition can fail, and x[k] and y can be equal. Then:

    - c[i] cannot hold when no candidate comes before or is branch i;
    - when a condition is fixed true, there must be a candidate, y is in the hull of the candidate values, and an
      only candidate is the taken branch: its condition holds, the earlier ones fail, and its value equals y.

    At the fixpoint, this is bound consistent on distinct variables. A narrowed y can leave one candidate, so one
    pass is not a fixpoint: the propagator is not idempotent.

    :param domains: the domains of the variables, the b conditions then the b values then y
    :type domains: NDArray
    :param parameters: the parameters, unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = (len(domains) - 1) // 2
    y = domains[2 * b]
    candidate_nb = 0
    candidate = -1
    hull_min = y[DOMAIN_MAX]
    hull_max = y[DOMAIN_MIN]
    taken = False  # a condition is fixed true, so a branch is taken
    i = 0
    while i < b:
        c = domains[i]
        if c[DOMAIN_MAX] == 1:
            x = domains[b + i]
            low = max(x[DOMAIN_MIN], y[DOMAIN_MIN])
            high = min(x[DOMAIN_MAX], y[DOMAIN_MAX])
            if low <= high:
                candidate_nb += 1
                candidate = i
                hull_min = min(hull_min, low)
                hull_max = max(hull_max, high)
            elif candidate_nb == 0:
                # no branch up to i can be taken, so the first true condition is not c[i]
                if c[DOMAIN_MIN] == 1:
                    return PROP_INCONSISTENCY
                c[DOMAIN_MAX] = 0
            if c[DOMAIN_MIN] == 1:
                taken = True
                break  # the later branches cannot be taken
        i += 1
    if not taken:
        # each condition can fail, so y is free and keeps its bounds
        return PROP_ENTAILMENT if candidate_nb == 0 else PROP_CONSISTENCY
    if candidate_nb == 0:
        return PROP_INCONSISTENCY
    y[DOMAIN_MIN] = max(y[DOMAIN_MIN], hull_min)
    y[DOMAIN_MAX] = min(y[DOMAIN_MAX], hull_max)
    if candidate_nb == 1:
        # the only candidate is the taken branch
        for j in range(candidate):
            if domains[j, DOMAIN_MAX] == 1:
                domains[j, DOMAIN_MAX] = 0
        if domains[candidate, DOMAIN_MIN] == 0:
            domains[candidate, DOMAIN_MIN] = 1
        x = domains[b + candidate]
        x[DOMAIN_MIN] = max(x[DOMAIN_MIN], y[DOMAIN_MIN])
        x[DOMAIN_MAX] = min(x[DOMAIN_MAX], y[DOMAIN_MAX])
        if y[DOMAIN_MIN] == y[DOMAIN_MAX]:
            return PROP_ENTAILMENT  # the value of the taken branch and y are equal and ground
    return PROP_CONSISTENCY  # not idempotent: the engine calls it again after a change
