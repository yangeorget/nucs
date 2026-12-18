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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, EVENT_MASK_MIN_MAX, PROP_CONSISTENCY, PROP_INCONSISTENCY


def get_complexity_inverse(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    return n * n


def get_state_inverse(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of this propagator's state block: the one cell it reports its changes in.

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (0, 1)
    :rtype: tuple[int, int]
    """
    return 0, 1


@njit(cache=True)
def get_triggers_inverse(n: int, variable: int, parameters: NDArray) -> int:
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
def compute_domains_inverse(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Channels two inverse arrays next and prev of equal length: prev[j] = i iff next[i] = j.

    Each array's values are the node labels of the *other* array's index set, and the two index sets are
    numbered independently: next's i-th variable stands for node ``next_offset + i`` of prev's numbering and
    prev's j-th for node ``prev_offset + j`` of next's. Both default to 0, so the plain 0-based channelling
    needs no parameter; supplying the offsets lets a differently numbered pair (two 1-based MiniZinc arrays,
    say) be channelled without shifting every variable into an auxiliary one. Both arrays are first trimmed
    to their node labels, which is what bounds the indices this propagator derives from their values.

    :param domains: the domains of the variables, the next variables then the prev variables
    :type domains: NDArray
    :param parameters: the offset of the values next takes then the offset of the values prev takes, or no
        parameter at all when both are 0
    :type parameters: NDArray
    :param prop_state: this propagator's state block, whose first cell is the change report
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains) >> 1
    next = domains[:n]
    prev = domains[n:]
    next_offset = int(parameters[0]) if len(parameters) > 0 else 0
    prev_offset = int(parameters[1]) if len(parameters) > 1 else 0
    # cleared here and raised by each write below, so that the helpers need not return a change flag
    prop_state[0] = 0
    if not trim_domains_inverse(n, next, next_offset, prop_state) or not trim_domains_inverse(
        n, prev, prev_offset, prop_state
    ):
        return PROP_INCONSISTENCY
    return (
        PROP_CONSISTENCY
        if filter_domains_inverse(n, next, prev, next_offset, prev_offset, prop_state)
        and filter_domains_inverse(n, prev, next, prev_offset, next_offset, prop_state)
        else PROP_INCONSISTENCY
    )


@njit(cache=True)
def trim_domains_inverse(n: int, variables: NDArray, offset: int, prop_state: NDArray) -> bool:
    # an inverse array takes only the labels offset..offset + n - 1
    for i in range(n):
        # test before the write: the writes usually change nothing, and the engine needs to know
        if variables[i, DOMAIN_MIN] < offset:
            variables[i, DOMAIN_MIN] = offset
            prop_state[0] = 1
        if variables[i, DOMAIN_MAX] > offset + n - 1:
            variables[i, DOMAIN_MAX] = offset + n - 1
            prop_state[0] = 1
        if variables[i, DOMAIN_MIN] > variables[i, DOMAIN_MAX]:
            return False
    return True


@njit(cache=True)
def filter_domains_inverse(
    n: int, next: NDArray, prev: NDArray, next_offset: int, prev_offset: int, prop_state: NDArray
) -> bool:
    # prev[j] = i iff next[i] = j. So prev[j] can be node i only when the label of j is in the domain of next[i]. The
    # values of prev[j] are a contiguous run, so two pointers trim only the impossible prefix and suffix.
    for j in range(n):
        label = j + next_offset
        lo = prev[j, DOMAIN_MIN] - prev_offset
        hi = prev[j, DOMAIN_MAX] - prev_offset
        if lo == hi:  # prev[j] is fixed: propagate it to next
            # next[i] must take the label of j: fail when the label is outside its domain
            if label < next[lo, DOMAIN_MIN] or label > next[lo, DOMAIN_MAX]:
                return False
            if next[lo, DOMAIN_MIN] != label or next[lo, DOMAIN_MAX] != label:
                next[lo] = label
                prop_state[0] = 1
        else:
            # raise the lower bound past the first i where j is outside next[i]
            while lo <= hi and (label < next[lo, DOMAIN_MIN] or label > next[lo, DOMAIN_MAX]):
                lo += 1
            if lo > hi:  # no possible value is left
                return False
            if prev[j, DOMAIN_MIN] != lo + prev_offset:
                prev[j, DOMAIN_MIN] = lo + prev_offset
                prop_state[0] = 1
            # lower the upper bound past the last i where j is outside next[i]
            while label < next[hi, DOMAIN_MIN] or label > next[hi, DOMAIN_MAX]:
                hi -= 1
            if prev[j, DOMAIN_MAX] != hi + prev_offset:
                prev[j, DOMAIN_MAX] = hi + prev_offset
                prop_state[0] = 1
    return True
