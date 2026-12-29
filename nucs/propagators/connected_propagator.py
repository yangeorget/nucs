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

from nucs.numba_helper import njit_no_refcount
from nucs.propagators.subgraphs import compute_domains_subgraph, explain_subgraph


@njit_no_refcount
def compute_domains_connected(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements connected: the selected nodes and the selected edges form one connected subgraph of a fixed undirected graph.

    The variables are a boolean for each node, then a boolean for each edge. The two ends of a selected edge are selected,
    at least one node is selected, and the selected edges connect all the selected nodes. A selected edge can close a
    cycle.

    For example, on the path 0 - 1 - 2 with the nodes 0 and 2 selected: node 1 and the two edges are on all the paths
    between them, so they are selected.

    :param domains: the domains of the nodes, then of the edges
    :type domains: NDArray
    :param parameters: the number of nodes, then the first end of each edge, then the second end of each edge, with the
                       nodes numbered from 0
    :type parameters: NDArray
    :param prop_state: this propagator's state block: the edges of each node, and scratch
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    return compute_domains_subgraph(domains, parameters, prop_state, False)


@njit(cache=True)
def explain_connected(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of connected (see explain_subgraph).

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the number of nodes, then the two ends of the edges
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
    return explain_subgraph(domains, parameters, False, var_idx, side, value, out)
