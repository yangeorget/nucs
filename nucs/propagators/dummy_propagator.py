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

from nucs.constants import PROP_CONSISTENCY
from nucs.numba_helper import njit_no_refcount


def get_complexity_dummy(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    return 0


@njit_no_refcount
def compute_domains_dummy(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    A propagator that does nothing.

    :param domains: the domains of the variables, unused here
    :type domains: NDArray
    :param parameters: the parameters, unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block, unused here
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    return PROP_CONSISTENCY
