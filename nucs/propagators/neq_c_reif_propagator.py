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
from nucs.propagators.eq_c_reif_propagator import explain_reified_eq_c


def get_complexity_neq_c_reif(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    return 1


@njit(cache=True)
def get_triggers_neq_c_reif(n: int, variable: int, parameters: NDArray) -> int:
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
def compute_domains_neq_c_reif(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`b \\Leftrightarrow x \\neq c` for a constant c (the specialization of ``int_ne_reif``
    when one operand is constant, mirroring ``eq_c_reif``).

    :param domains: the domains of the variables, b is the first domain, x the second
    :type domains: NDArray
    :param parameters: c is the first parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    c = int(parameters[0])
    if b[DOMAIN_MAX] == 0:  # b is false: x = c
        if c < x[DOMAIN_MIN] or c > x[DOMAIN_MAX]:
            return PROP_INCONSISTENCY
        x[:] = c
        return PROP_ENTAILMENT
    elif b[DOMAIN_MIN] == 1:  # b is true: x != c (bounds can only drop c when it sits on a bound)
        if x[DOMAIN_MIN] == c:
            x[DOMAIN_MIN] = c + 1
            if x[DOMAIN_MIN] > x[DOMAIN_MAX]:
                return PROP_INCONSISTENCY
        if x[DOMAIN_MAX] == c:
            x[DOMAIN_MAX] = c - 1
            if x[DOMAIN_MIN] > x[DOMAIN_MAX]:
                return PROP_INCONSISTENCY
    if x[DOMAIN_MIN] > c or x[DOMAIN_MAX] < c:  # x != c is entailed -> b = 1
        b[:] = 1
        return PROP_ENTAILMENT
    elif x[DOMAIN_MIN] == c and x[DOMAIN_MAX] == c:  # x = c is entailed -> b = 0
        b[:] = 0
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


@njit(cache=True)
def explain_neq_c_reif(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of b <-> x != c, and of b -> x != c, whose inferences are a part of these.

    :param domains: the bounds of b and x when the call read them
    :type domains: NDArray
    :param parameters: c is the first parameter
    :type parameters: NDArray
    :param var_idx: the variable of the literal, 0 for b, 1 for x, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [v >= value], DOMAIN_MAX for [v <= value]
    :type side: int
    :param value: the value of the literal, unused here
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    return explain_reified_eq_c(domains, int(parameters[0]), False, var_idx, side, out)
