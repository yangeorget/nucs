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

from nucs.numba_helper import njit_no_refcount
from nucs.propagators.arg_max_propagator import compute_domains_arg_extremum, explain_arg_extremum


@njit_no_refcount
def compute_domains_arg_min(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements arg_min: the index is the position of the first minimum of x_0, ..., x_{n-1}.

    :math:`index = o + \\min \\{ i \\mid x_i = \\min_j x_j \\}`. The variables are x_0, ..., x_{n-1}, then the index.
    The parameter o is the value of the index for x_0: 0 when the positions count from 0, 1 for a MiniZinc array. When
    several x_i have the minimum value, the index is the first of them.

    For example, with x_0 in [0, 5], x_1 in [1, 2], x_2 in [3, 5], o = 1 and the index in [1, 3]: x_2 is at least 3 and
    x_1 is at most 2, so x_2 is never the minimum, and the index becomes [1, 2].

    :param domains: the domains of the variables: x_0, ..., x_{n-1}, then the index
    :type domains: NDArray
    :param parameters: the parameters: o, the value of the index for x_0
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
