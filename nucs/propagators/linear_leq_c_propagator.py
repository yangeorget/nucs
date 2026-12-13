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
from collections.abc import Sequence

from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    EVENT_MASK_MAX,
    EVENT_MASK_MIN,
    EVENT_MASK_NONE,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.propagators.explanations import explain_naive, write_literal

# How explain_linear reads the factors a_i and the constant c of sum(a_i * x_i) <op> c.
LINEAR_TERMS_FACTORS = 0  # a_i is parameters[i], c is the last parameter: the linear_* propagators
LINEAR_TERMS_ONES = 1  # a_i is 1, c is parameters[0]: the sum_*_c propagators
LINEAR_TERMS_SUM_EQ = 2  # a_i is 1, but -1 for the last variable, and c is 0: sum_eq

# The relation <op> of sum(a_i * x_i) <op> c, for explain_linear.
LINEAR_RELATION_LEQ = 0
LINEAR_RELATION_GEQ = 1
LINEAR_RELATION_EQ = 2


def get_complexity_linear_leq_c(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    return n


def get_state_linear_leq_c(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of this propagator's state block: the one cell it reports its changes in.

    The cell is untrailed, and could not be anything else: it describes the call that has just happened,
    not the node, so there is nothing about it to restore. The engine pre-sets it to 1 and reads it back
    once, between the call and the write-back it decides.

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (0, 1)
    :rtype: tuple[int, int]
    """
    return 0, 1


@njit(cache=True)
def get_triggers_linear_leq_c(n: int, variable: int, parameters: NDArray) -> int:
    """
    Returns the triggers for this propagator.

    :param n: the number of variables
    :type n: int
    :param variable: the variable index
    :type variable: int
    :param parameters: the parameters
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    if parameters[variable] == 0:
        return EVENT_MASK_NONE
    return EVENT_MASK_MAX if parameters[variable] < 0 else EVENT_MASK_MIN


@njit(cache=True)
def compute_domains_linear_leq_c(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`\\sum_i a_i * x_i <= a_{n}`.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: the parameters of the propagator, a is an alias for parameters
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    factors = parameters[:-1]
    n = len(factors)
    # domain_sum_min / domain_sum_max bracket the value of (sum a_i * x_i - a_n): domain_sum_min is
    # its largest possible value, domain_sum_max its smallest. The constraint holds when this value
    # can be <= 0, i.e. domain_sum_max <= 0; it is entailed once domain_sum_min <= 0.
    domain_sum_min = domain_sum_max = -parameters[-1]
    for i in range(n):
        factor = factors[i]
        x_min = domains[i, DOMAIN_MIN]
        x_max = domains[i, DOMAIN_MAX]
        if factor > 0:
            domain_sum_min += factor * x_max
            domain_sum_max += factor * x_min
        else:
            domain_sum_min += factor * x_min
            domain_sum_max += factor * x_max
    if domain_sum_min <= 0:
        return PROP_ENTAILMENT
    if domain_sum_max > 0:
        return PROP_INCONSISTENCY
    # A single pass reaches the fixpoint: the bounds are derived from domain_sum_max, and
    # tightening x_max (factor > 0) or x_min (factor < 0) never changes domain_sum_max, so a
    # second pass would compute the same bounds. domain_sum_min is updated to detect entailment.
    changed = False
    for i in range(n):
        factor = factors[i]
        if factor == 0:
            continue
        x_min = domains[i, DOMAIN_MIN]
        x_max = domains[i, DOMAIN_MAX]
        if x_min == x_max:
            continue
        if factor > 0:
            new_max = x_min + (-domain_sum_max // factor)
            if new_max < x_max:
                domains[i, DOMAIN_MAX] = new_max
                domain_sum_min += factor * (new_max - x_max)
                changed = True
        else:
            new_min = x_max - (domain_sum_max // factor)
            if new_min > x_min:
                domains[i, DOMAIN_MIN] = new_min
                domain_sum_min += factor * (new_min - x_min)
                changed = True
    if domain_sum_min <= 0:
        return PROP_ENTAILMENT
    if not changed:
        prop_state[0] = 0  # nothing written: the engine can skip the write-back scan
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def linear_factor(parameters: NDArray, terms: int, i: int, n: int) -> int:
    """
    Returns the factor of a term of a linear constraint.

    :param parameters: the parameters of the propagator
    :type parameters: NDArray
    :param terms: how to read the factors, a LINEAR_TERMS_* constant
    :type terms: int
    :param i: the index of the term
    :type i: int
    :param n: the number of terms
    :type n: int

    :return: the factor of the term
    :rtype: int
    """
    if terms == LINEAR_TERMS_FACTORS:
        return int(parameters[i])
    if terms == LINEAR_TERMS_SUM_EQ and i == n - 1:
        return -1
    return 1


@njit(cache=True, inline="always")
def linear_constant(parameters: NDArray, terms: int) -> int:
    """
    Returns the constant of a linear constraint.

    :param parameters: the parameters of the propagator
    :type parameters: NDArray
    :param terms: how to read the constant, a LINEAR_TERMS_* constant
    :type terms: int

    :return: the constant
    :rtype: int
    """
    if terms == LINEAR_TERMS_FACTORS:
        return int(parameters[-1])
    if terms == LINEAR_TERMS_ONES:
        return int(parameters[0])
    return 0


@njit(cache=True, inline="always")
def linear_slack(domains: NDArray, parameters: NDArray, terms: int, sign: int, var_idx: int) -> int:
    """
    Returns sign * c minus the smallest value of sum(sign * a_i * x_i) over the terms other than var_idx: the room
    that the side sum(sign * a_i * x_i) <= sign * c leaves to the term var_idx, negative when the side fails.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the parameters of the propagator
    :type parameters: NDArray
    :param terms: how to read the factors and the constant, a LINEAR_TERMS_* constant
    :type terms: int
    :param sign: 1 for the side sum(a_i * x_i) <= c, -1 for the side sum(a_i * x_i) >= c
    :type sign: int
    :param var_idx: the term to leave out, -1 for none
    :type var_idx: int

    :return: the slack
    :rtype: int
    """
    n = len(domains)
    slack = sign * linear_constant(parameters, terms)
    for i in range(n):
        if i != var_idx:
            factor = sign * linear_factor(parameters, terms, i, n)
            slack -= factor * int(domains[i, DOMAIN_MIN if factor > 0 else DOMAIN_MAX])
    return slack


@njit(cache=True, inline="always")
def explain_linear(
    domains: NDArray,
    parameters: NDArray,
    terms: int,
    relation: int,
    var_idx: int,
    side: int,
    value: int,
    out: NDArray,
) -> int:
    """
    Explains a literal, or a failure, of sum(a_i * x_i) <= c, >= c or = c (design/proposals/lcg.md, 5.2).

    The side sum(s * a_i * x_i) <= s * c (s is 1 or -1) bounds each term by the smallest values of the other terms:
    the explanation is [x_i >= min_i] for s * a_i > 0, and [x_i <= max_i] for s * a_i < 0, for each other term with a
    factor. For a literal, s is the side that bounds the variable in the direction of the literal; for a failure, it is
    the side that the bounds violate.

    This is correct only when the bounds that the call read force the literal, or the failure. The loop of
    linear_eq_c can use a bound that the call changed (5.2): then the explanation falls back to the naive one.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the parameters of the propagator
    :type parameters: NDArray
    :param terms: how to read the factors and the constant, a LINEAR_TERMS_* constant
    :type terms: int
    :param relation: the relation, a LINEAR_RELATION_* constant
    :type relation: int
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
    n = len(domains)
    if var_idx >= 0:
        # the side that bounds x from above (s * a > 0) gives [x <= v], the other one [x >= v]
        sign = 1 if (side == DOMAIN_MAX) == (linear_factor(parameters, terms, var_idx, n) > 0) else -1
        if (relation == LINEAR_RELATION_LEQ and sign < 0) or (relation == LINEAR_RELATION_GEQ and sign > 0):
            return explain_naive(domains, parameters, var_idx, side, value, out)
        factor = sign * linear_factor(parameters, terms, var_idx, n)
        slack = linear_slack(domains, parameters, terms, sign, var_idx)
        # factor * x <= slack; a term with no factor is bounded by no side
        if factor == 0 or (factor > 0 and slack // factor > value) or (factor < 0 and -(slack // -factor) < value):
            return explain_naive(domains, parameters, var_idx, side, value, out)
    else:
        if relation != LINEAR_RELATION_GEQ and linear_slack(domains, parameters, terms, 1, -1) < 0:
            sign = 1
        elif relation != LINEAR_RELATION_LEQ and linear_slack(domains, parameters, terms, -1, -1) < 0:
            sign = -1
        else:
            return explain_naive(domains, parameters, var_idx, side, value, out)
    row = 0
    for i in range(n):
        if i != var_idx:
            factor = sign * linear_factor(parameters, terms, i, n)
            if factor > 0:
                row = write_literal(out, row, i, DOMAIN_MIN, domains[i, DOMAIN_MIN])
            elif factor < 0:
                row = write_literal(out, row, i, DOMAIN_MAX, domains[i, DOMAIN_MAX])
    return row


@njit(cache=True)
def explain_linear_leq_c(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of sum(a_i * x_i) <= c.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the factors a_i, then c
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
    return explain_linear(domains, parameters, LINEAR_TERMS_FACTORS, LINEAR_RELATION_LEQ, var_idx, side, value, out)
