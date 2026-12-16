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

from nucs.constants import EVENT_MASK_MIN_MAX
from nucs.propagators.arg_max_propagator import compute_domains_arg_extremum, explain_arg_extremum


def get_complexity_arg_min(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: the time complexity of the propagator
    :rtype: int
    """
    return n


@njit(cache=True)
def get_triggers_arg_min(n: int, variable: int, parameters: NDArray) -> int:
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
    return EVENT_MASK_MIN_MAX


@njit(cache=True)
def compute_domains_arg_min(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x_{n} = o + \\min \\{ i \\mid x_i = \\min_j x_j \\}`: x_n is the index of the first minimum
    of the x_i, where o is the index of x_0.

    :param domains: the domains of the variables: the x_i, then the index
    :type domains: NDArray
    :param parameters: the parameters: o, the index of x_0
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    return compute_domains_arg_extremum(domains, parameters, False)


@njit(cache=True)
def explain_arg_min(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of arg_min, as arg_max through the negation of all the values.

    :param domains: the bounds that the call read: the x_i, then the index
    :type domains: NDArray
    :param parameters: the parameters: the index of x_0
    :type parameters: NDArray
    :param var_idx: the variable of the literal, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    return explain_arg_extremum(domains, parameters, False, var_idx, side, value, out)
