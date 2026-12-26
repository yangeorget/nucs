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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.comparisons import filter_leq_c

# The state block: the two resumable positions of the automaton, then the change report.
STATE_Q = 0  # trailed: alpha in the paper
STATE_R = 1  # trailed: beta in the paper
STATE_REPORT = 2  # the first hint cell


def get_state_lexleq(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of the state block: where the scan stopped, and the change report.

    q is the length of the prefix where x_i = y_i is enforced: these positions are ground on both sides, so the prefix
    is monotone in a branch and q is trailed. r is trailed for the same reason (Carlsson and Beldiceanu: "in state 2,
    any letter before pos. beta is ignored").

    s is not trailed. The paper skips past s because a later event will report a position before it; the NuCS engine
    wakes a propagator once for all its changes, so there is no later event, and the conditions at s are not monotone.

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (2, 1)
    :rtype: tuple[int, int]
    """
    return 2, 1


@njit(cache=True, inline="always")
def enforce_leq(x: NDArray, y: NDArray, i: int, c: int, prop_state: NDArray) -> int:
    """
    Enforces x_i <= y_i + c, and records that the propagator wrote when a bound moves.

    The filtering is spread over four functions, so each write sets the report cell, which compute_domains_lexleq clears
    first.

    :param x: the domains of the first vector
    :type x: NDArray
    :param y: the domains of the second vector
    :type y: NDArray
    :param i: the position
    :type i: int
    :param c: 0 for x_i <= y_i, -1 for x_i < y_i
    :type c: int
    :param prop_state: this propagator's state block
    :type prop_state: NDArray

    :return: the status of the propagation of x_i <= y_i + c (consistency, inconsistency or entailment)
    :rtype: int
    """
    x_max = x[i, DOMAIN_MAX]
    y_min = y[i, DOMAIN_MIN]
    status = filter_leq_c(x[i], y[i], c)
    if x[i, DOMAIN_MAX] != x_max or y[i, DOMAIN_MIN] != y_min:
        prop_state[STATE_REPORT] = 1
    return status


# The four states of the automaton, each inlined in the one that calls it: with calls, lexleq was 1.14 times slower on a
# 6 x 9 matrix with ordered rows and columns.
@njit(cache=True, inline="always")
def compute_domains_4(x: NDArray, y: NDArray, n: int, i: int, q: int, prop_state: NDArray) -> int:
    while i < n and x[i, DOMAIN_MIN] == y[i, DOMAIN_MAX]:
        i += 1
    if i < n and x[i, DOMAIN_MIN] > y[i, DOMAIN_MAX]:
        return enforce_leq(x, y, q, -1, prop_state)
    # u = 4
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def compute_domains_3(x: NDArray, y: NDArray, n: int, i: int, q: int, prop_state: NDArray) -> int:
    while i < n and x[i, DOMAIN_MAX] == y[i, DOMAIN_MIN]:
        i += 1
    if i == n or x[i, DOMAIN_MAX] < y[i, DOMAIN_MIN]:
        return enforce_leq(x, y, q, 0, prop_state)
    # u = 3
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def compute_domains_2(x: NDArray, y: NDArray, n: int, i: int, q: int, prop_state: NDArray) -> int:
    while i < n and x[i, DOMAIN_MIN] == x[i, DOMAIN_MAX] == y[i, DOMAIN_MIN] == y[i, DOMAIN_MAX]:
        i += 1
        prop_state[STATE_R] = i
    if i == n or x[i, DOMAIN_MAX] < y[i, DOMAIN_MIN]:
        return enforce_leq(x, y, q, 0, prop_state)
    if x[i, DOMAIN_MIN] > y[i, DOMAIN_MAX]:
        return enforce_leq(x, y, q, -1, prop_state)
    if x[i, DOMAIN_MAX] == y[i, DOMAIN_MIN] and x[i, DOMAIN_MIN] < y[i, DOMAIN_MAX]:
        return compute_domains_3(x, y, n, i + 1, q, prop_state)
    if x[i, DOMAIN_MIN] == y[i, DOMAIN_MAX] and x[i, DOMAIN_MAX] > y[i, DOMAIN_MIN]:
        return compute_domains_4(x, y, n, i + 1, q, prop_state)
    # u = 2
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def compute_domains_1(x: NDArray, y: NDArray, n: int, q: int, r: int, prop_state: NDArray) -> int:
    while q < n and x[q, DOMAIN_MIN] == y[q, DOMAIN_MAX]:
        enforce_leq(x, y, q, 0, prop_state)  # it makes the two values equal, so it cannot fail
        q += 1
        prop_state[STATE_Q] = q
    if q == n or x[q, DOMAIN_MAX] < y[q, DOMAIN_MIN]:
        return PROP_ENTAILMENT
    if enforce_leq(x, y, q, 0, prop_state) == PROP_INCONSISTENCY:
        return PROP_INCONSISTENCY
    if r <= q + 1:
        r = prop_state[STATE_R] = q + 1
    return compute_domains_2(x, y, n, r, q, prop_state)


@njit_no_refcount
def compute_domains_lexleq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements lexicographic leq: :math:`x <_leq y`.
    See https://www.diva-portal.org/smash/record.jsf?pid=diva2:1041533.

    :param domains: the domains of the variables,
           x is the list of the first n domains,
           y is the list of the last n domains
    :type domains: NDArray
    :param parameters: unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block, whose first cell is the change report
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains) >> 1
    prop_state[STATE_REPORT] = 0  # cleared here and raised again by any write, see enforce_leq
    # start the scan after the prefix that is already known equal (see get_state_lexleq)
    return compute_domains_1(domains[:n], domains[n:], n, prop_state[STATE_Q], prop_state[STATE_R], prop_state)
