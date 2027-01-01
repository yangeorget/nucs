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
"""
The live lists: shorter lists of decision variables for the variable heuristics.

A variable heuristic scans the decision variables of its search at each choice, and deep in the search most of them are
bound. When at least half of the variables of a list are bound, the search copies the others into a new list, in the
same order, and gives this one to the heuristic. A heuristic that ignores the bound variables then makes the same
choice, so the search tree does not change.

The lists are a stack. A list stays correct below the node that made it, because the variables that are bound there stay
bound. So each row keeps the level of its node, and the search removes the rows whose level is above the lowest level
that it came back to since the last choice.

The search does not look at a list at each choice: the count of the variables that are bound at one node tells how many
more must be bound before the list can lose half of its variables. This is also correct only below that node. So each
look adds a row, also when the list stays the same.

The searches are sequential: a row for a search also says that all the variables of the earlier searches are bound, so
the next choices start at this search.

The length of a new list is at most half of the length of the list that it comes from. So the lists of a search need at
most as many cells as its decision variables, and they are after the decision variables of all the searches:

[ decision variables of search 0 | ... | of search S - 1 | live lists of search 0 | ... | of search S - 1 ]
"""

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN

# The columns of a row
LIVE_LIST_LEVEL = 0  # the choice point of the node that made the row
LIVE_LIST_SEARCH = 1
LIVE_LIST_START = 2  # the slice of the variables
LIVE_LIST_END = 3
LIVE_LIST_UNBOUND_NB = 4  # look at the list again when the problem has at most this number of unbound variables
LIVE_LIST_WIDTH = 5

LIVE_LIST_MIN_LENGTH = 16  # a shorter list is not worth a copy


def live_lists_create(
    decision_variables: NDArray, decision_variables_offsets: NDArray, domain_nb: int
) -> tuple[NDArray, NDArray]:
    """
    Allocates the live lists.

    :param decision_variables: the concatenation of the per-search decision variable arrays
    :type decision_variables: NDArray
    :param decision_variables_offsets: the CSR offsets delimiting each search's slice of decision_variables
    :type decision_variables_offsets: NDArray
    :param domain_nb: the number of domains
    :type domain_nb: int

    :return: the decision variables followed by the cells of the live lists, and the rows of the stack
    :rtype: Tuple[NDArray, NDArray]
    """
    # for each search, a row for its decision variables and a row for the first look; then, on one branch, each look comes
    # after at least one variable was bound
    row_nb = 2 * (len(decision_variables_offsets) - 1) + domain_nb
    return (
        np.concatenate((decision_variables, np.zeros_like(decision_variables))),
        np.zeros((row_nb, LIVE_LIST_WIDTH), dtype=np.int64),
    )


@njit(cache=True, inline="always")
def live_lists_pop(live_lists: NDArray, live_list_nb: int, level: int) -> int:
    """
    Returns the number of the rows that stay correct after the search came back to a level.

    :param live_lists: the rows of the live lists
    :type live_lists: NDArray
    :param live_list_nb: the number of rows in use
    :type live_list_nb: int
    :param level: the lowest level since the last choice
    :type level: int

    :return: the number of rows in use
    :rtype: int
    """
    while live_list_nb > 0 and live_lists[live_list_nb - 1, LIVE_LIST_LEVEL] > level:
        live_list_nb -= 1
    return live_list_nb


@njit(cache=True, inline="always")
def live_lists_push(
    live_lists: NDArray, live_list_nb: int, level: int, search_idx: int, start: int, end: int, unbound_nb: int
) -> int:
    """
    Adds a row to the live lists.

    :param live_lists: the rows of the live lists
    :type live_lists: NDArray
    :param live_list_nb: the number of rows in use
    :type live_list_nb: int
    :param level: the level of the node
    :type level: int
    :param search_idx: the search that owns the list
    :type search_idx: int
    :param start: the first cell of the list
    :type start: int
    :param end: the cell after the last cell of the list
    :type end: int
    :param unbound_nb: the number of unbound variables of the problem at which to look at the list again
    :type unbound_nb: int

    :return: the number of rows in use
    :rtype: int
    """
    row = live_lists[live_list_nb]
    row[LIVE_LIST_LEVEL] = level
    row[LIVE_LIST_SEARCH] = search_idx
    row[LIVE_LIST_START] = start
    row[LIVE_LIST_END] = end
    row[LIVE_LIST_UNBOUND_NB] = unbound_nb if end - start >= LIVE_LIST_MIN_LENGTH else -1
    return live_list_nb + 1


@njit(cache=True, inline="always")
def live_lists_update(
    domains: NDArray,
    decision_variables: NDArray,
    decision_variables_offsets: NDArray,
    live_lists: NDArray,
    live_list_nb: int,
    level: int,
    search_idx: int,
    unbound_nb: int,
) -> int:
    """
    Makes the last row the list to give to the heuristic of a search, whose earlier searches have no unbound variable.

    It reads a list only when enough variables were bound since the last time: at least as many as the list needs to
    lose half of its variables. So a choice costs at most one more scan of the list.

    :param domains: the domains
    :type domains: NDArray
    :param decision_variables: the decision variables, followed by the cells of the live lists
    :type decision_variables: NDArray
    :param decision_variables_offsets: the CSR offsets delimiting each search's slice of decision_variables
    :type decision_variables_offsets: NDArray
    :param live_lists: the rows of the live lists
    :type live_lists: NDArray
    :param live_list_nb: the number of rows in use
    :type live_list_nb: int
    :param level: the level of the node
    :type level: int
    :param search_idx: the search that makes the choice
    :type search_idx: int
    :param unbound_nb: the number of unbound variables of the problem
    :type unbound_nb: int

    :return: the number of rows in use, at least 1
    :rtype: int
    """
    if live_list_nb == 0 or live_lists[live_list_nb - 1, LIVE_LIST_SEARCH] != search_idx:
        live_list_nb = live_lists_push(
            live_lists,
            live_list_nb,
            level,
            search_idx,
            decision_variables_offsets[search_idx],
            decision_variables_offsets[search_idx + 1],
            unbound_nb,
        )
    row = live_lists[live_list_nb - 1]
    if unbound_nb > row[LIVE_LIST_UNBOUND_NB]:
        return live_list_nb
    start = row[LIVE_LIST_START]
    end = row[LIVE_LIST_END]
    half = (end - start) >> 1
    first_cell = decision_variables_offsets[len(decision_variables_offsets) - 1]
    new_start = end if start >= first_cell else first_cell + decision_variables_offsets[search_idx]
    live_nb = 0
    for idx in range(start, end):
        variable = decision_variables[idx]
        if domains[variable, DOMAIN_MIN] != domains[variable, DOMAIN_MAX]:
            if live_nb < half:
                decision_variables[new_start + live_nb] = variable
            live_nb += 1
    if live_nb > half:
        # too long: keep the list, and wait until the difference is bound
        return live_lists_push(live_lists, live_list_nb, level, search_idx, start, end, unbound_nb - (live_nb - half))
    return live_lists_push(
        live_lists,
        live_list_nb,
        level,
        search_idx,
        new_start,
        new_start + live_nb,
        unbound_nb - (live_nb - (live_nb >> 1)),
    )
