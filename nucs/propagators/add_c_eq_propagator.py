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
def compute_domains_add_c_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x + c = y`.

    :param domains: the domains of the variables, x is the first domain, y the second
    :type domains: NDArray
    :param parameters: the constant c, parameters[0]
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency or inconsistency) as an int
    :rtype: int
    """
    x = domains[0]
    y = domains[1]
    c = int(parameters[0])
    y[DOMAIN_MIN] = max(y[DOMAIN_MIN], x[DOMAIN_MIN] + c)
    y[DOMAIN_MAX] = min(y[DOMAIN_MAX], x[DOMAIN_MAX] + c)
    if y[DOMAIN_MIN] > y[DOMAIN_MAX]:
        return PROP_INCONSISTENCY
    # y is now in [x.min + c, x.max + c], so y - c is in the bounds of x: assign x directly, with no test
    x[DOMAIN_MIN] = y[DOMAIN_MIN] - c
    x[DOMAIN_MAX] = y[DOMAIN_MAX] - c
    if x[DOMAIN_MIN] == x[DOMAIN_MAX]:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY
