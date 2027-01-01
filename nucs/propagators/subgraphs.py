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
The state block, the filtering and the explanations of the propagators of a subgraph: connected and tree.

The graph is fixed and undirected. The variables are a boolean for each node, then a boolean for each edge: true when
the node, or the edge, is selected. A node or an edge is possible when it can still be selected.

The parameters are the number of nodes, then the first end of each edge, then the second end of each edge. The nodes are
numbered from 0. A loop (an edge with the same node at its two ends) and parallel edges are permitted.
"""

from collections.abc import Sequence

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.propagators.explanations import explain_naive, write_literal

STATE_GRAPH_BUILT = 0  # hint: 1 when the cells of the graph are written
STATE_GRAPH = 1  # hint: the offsets of the links of each node, then the links, then the scratch

SCRATCH_NB = 7  # the arrays of scratch, with a cell for each node

NO_EDGE = (1 << 32) - 1  # the edge that reaches the start of the walk; the indices are unsigned


def get_state_subgraph(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of the state block: a flag, the links of each node, and scratch for the walk.

    The links are a hint: the graph is a parameter, so what the first call writes is valid in each node of the search.
    The scratch is written before it is read. So nothing is trailed.

    It also raises a ValueError when the parameters do not agree with the number of variables, or when an end of an edge
    is not a node: compute_domains_subgraph would read and write outside its arrays.

    :param n: the number of variables, the nodes and the edges
    :type n: int
    :param parameters: the number of nodes, then the two ends of the edges
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb)
    :rtype: tuple[int, int]
    """
    node_nb = parameters[0]
    if node_nb > n or len(parameters) != 1 + 2 * (n - node_nb):
        raise ValueError(
            f"connected and tree need a variable for each node and each edge, then the two ends of each edge: {n} "
            f"variables, {node_nb} nodes and {len(parameters) - 1} ends do not agree"
        )
    for end in parameters[1:]:
        if not 0 <= end < node_nb:
            raise ValueError(f"connected and tree need the ends of the edges in 0..{node_nb - 1}, not {end}")
    return 0, STATE_GRAPH + node_nb + 1 + 4 * (n - node_nb) + SCRATCH_NB * node_nb


@njit(cache=True, inline="always")
def build_graph(node_nb: int, ends: NDArray, others: NDArray, offsets: NDArray, links: NDArray) -> None:
    """
    Writes the links of each node. A link is two cells: an edge, and the node at its other end. Those of node x are the
    links offsets[x] to offsets[x + 1] - 1. A loop gives two links.

    :param node_nb: the number of nodes
    :type node_nb: int
    :param ends: the first end of each edge
    :type ends: NDArray
    :param others: the second end of each edge
    :type others: NDArray
    :param offsets: gets the offsets, one more than the nodes
    :type offsets: NDArray
    :param links: gets the links, four cells for each edge
    :type links: NDArray
    """
    for node in range(node_nb + 1):
        offsets[node] = 0
    for edge in range(len(ends)):
        offsets[ends[edge]] += 1
        offsets[others[edge]] += 1
    total = 0
    for node in range(node_nb + 1):
        total += offsets[node]
        offsets[node] = total  # the end of the node: the loop below moves it back to its start
    for edge in range(len(ends)):
        for node, other in ((ends[edge], others[edge]), (others[edge], ends[edge])):
            offsets[node] -= 1
            links[2 * offsets[node]] = edge
            links[2 * offsets[node] + 1] = other


@njit(cache=True, inline="always")
def find_root(roots: NDArray, node: int) -> int:
    """
    Returns the representative of the component of a node, and makes the next searches shorter.

    :param roots: a node of the same component for each node, itself for a representative
    :type roots: NDArray
    :param node: the node
    :type node: int

    :return: the representative
    :rtype: int
    """
    while roots[node] != node:
        roots[node] = roots[roots[node]]
        node = roots[node]
    return node


@njit(cache=True, inline="always")
def compute_domains_subgraph(domains: NDArray, parameters: NDArray, prop_state: NDArray, is_tree: bool) -> int:
    """
    Filters a connected subgraph, or a tree, in one pass over the graph:

    - the ends of a selected edge are selected, and an edge with an impossible end is not;
    - for a tree, an edge between two nodes that selected edges already connect is not selected;
    - a node that the possible edges do not connect to a selected node is not selected;
    - a node, or an edge, on all the paths between two selected nodes is selected;
    - at least one node is selected.

    It is bounds consistent and idempotent (design/propagators.md, "A subgraph in one pass", has the proof).

    :param domains: the domains of the nodes, then of the edges
    :type domains: NDArray
    :param parameters: the number of nodes, then the two ends of the edges
    :type parameters: NDArray
    :param prop_state: this propagator's state block
    :type prop_state: NDArray
    :param is_tree: whether the subgraph has no cycle
    :type is_tree: bool

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    node_nb = int(parameters[0])
    edge_nb = len(domains) - node_nb
    edges = domains[node_nb:]
    graph = parameters.view(np.uint32)
    ends = graph[1 : 1 + edge_nb]
    others = graph[1 + edge_nb : 1 + 2 * edge_nb]
    state = prop_state.view(np.uint32)
    offsets = state[STATE_GRAPH : STATE_GRAPH + node_nb + 1]
    links = state[STATE_GRAPH + node_nb + 1 : STATE_GRAPH + node_nb + 1 + 4 * edge_nb]
    scratch = state[STATE_GRAPH + node_nb + 1 + 4 * edge_nb :]
    if prop_state[STATE_GRAPH_BUILT] == 0:
        build_graph(node_nb, ends, others, offsets, links)
        prop_state[STATE_GRAPH_BUILT] = 1
    roots = scratch[0:node_nb]  # the components of the selected edges
    for node in range(node_nb):
        roots[node] = node
    merge_nb = 0
    for edge in range(edge_nb):
        if edges[edge, DOMAIN_MIN] == 1:
            x, y = ends[edge], others[edge]
            if domains[x, DOMAIN_MAX] == 0 or domains[y, DOMAIN_MAX] == 0:
                return PROP_INCONSISTENCY
            domains[x, DOMAIN_MIN] = 1
            domains[y, DOMAIN_MIN] = 1
            x_root, y_root = find_root(roots, x), find_root(roots, y)
            if x_root != y_root:
                roots[x_root] = y_root
                merge_nb += 1
            elif is_tree:
                return PROP_INCONSISTENCY
    for edge in range(edge_nb):
        if edges[edge, DOMAIN_MIN] < edges[edge, DOMAIN_MAX]:
            x, y = ends[edge], others[edge]
            if (
                domains[x, DOMAIN_MAX] == 0
                or domains[y, DOMAIN_MAX] == 0
                or (is_tree and find_root(roots, x) == find_root(roots, y))
            ):
                edges[edge, DOMAIN_MAX] = 0
    # the walk starts from a selected node
    start = -1
    possible = -1
    possible_nb = 0
    for node in range(node_nb):
        if domains[node, DOMAIN_MIN] == 1:
            start = node
            break
        if domains[node, DOMAIN_MAX] == 1:
            possible = node
            possible_nb += 1
    if start == -1:
        if possible_nb == 0:
            return PROP_INCONSISTENCY
        if possible_nb > 1:
            return PROP_CONSISTENCY
        domains[possible, DOMAIN_MIN] = 1
        start = possible
    orders = scratch[node_nb : 2 * node_nb]  # when the walk reaches each node, from 1, or 0
    merge_nb += _select_cut_nodes_and_edges(domains, edges, offsets, links, start, scratch)
    selected_nb = 0
    free_nb = 0
    for node in range(node_nb):
        if orders[node] == 0 and domains[node, DOMAIN_MAX] == 1:
            if domains[node, DOMAIN_MIN] == 1:
                return PROP_INCONSISTENCY
            domains[node, DOMAIN_MAX] = 0
        selected_nb += domains[node, DOMAIN_MIN]
        free_nb += domains[node, DOMAIN_MAX] - domains[node, DOMAIN_MIN]
    for edge in range(edge_nb):
        if orders[ends[edge]] == 0:  # with a possible edge, the walk reaches the two ends or none
            edges[edge, DOMAIN_MAX] = 0
    # the selected edges connect all the nodes: for a tree, the rule on the cycles has removed the other edges
    return PROP_ENTAILMENT if free_nb == 0 and selected_nb - merge_nb == 1 else PROP_CONSISTENCY


@njit(cache=True, inline="always")
def _select_cut_nodes_and_edges(
    domains: NDArray, edges: NDArray, offsets: NDArray, links: NDArray, start: int, scratch: NDArray
) -> int:
    """
    Walks depth-first over the possible edges, and selects each node and each edge on all the paths between two selected
    nodes (Tarjan's articulation points and bridges).

    The start is selected, so a node separates two selected nodes when it separates the start from one of them: it is
    then enough to count the selected nodes below each node.

    :param domains: the domains of the nodes, then of the edges
    :type domains: NDArray
    :param edges: the domains of the edges
    :type edges: NDArray
    :param offsets: the offsets of the links of each node
    :type offsets: NDArray
    :param links: the links of each node (see build_graph)
    :type links: NDArray
    :param start: a selected node
    :type start: int
    :param scratch: scratch, whose cells from node_nb to 2 * node_nb get the order of each node in the walk, or 0
    :type scratch: NDArray

    :return: the number of edges that it selects
    :rtype: int
    """
    node_nb = len(offsets) - 1
    orders = scratch[node_nb : 2 * node_nb]
    lows = scratch[2 * node_nb : 3 * node_nb]  # the lowest order that the nodes below reach with one other edge
    selected_nbs = scratch[3 * node_nb : 4 * node_nb]  # the selected nodes below, itself included
    cursors = scratch[4 * node_nb : 5 * node_nb]  # the next link to follow
    vias = scratch[5 * node_nb : 6 * node_nb]  # the edge that reaches the node
    parents = scratch[6 * node_nb : 7 * node_nb]  # the node at the other end of this edge
    for node in range(node_nb):
        orders[node] = 0
    order = 1
    node = start
    orders[node] = lows[node] = order
    selected_nbs[node] = 1
    cursors[node] = offsets[node]
    vias[node] = NO_EDGE
    new_edge_nb = 0
    while True:
        # the links of the node, up to the next node that the walk has not reached
        via = vias[node]
        low = lows[node]
        cursor = cursors[node]
        stop = offsets[node + 1]
        child = -1
        while cursor < stop and child == -1:
            edge = links[2 * cursor]
            other = links[2 * cursor + 1]
            cursor += 1
            if edges[edge, DOMAIN_MAX] == 0:
                continue
            if orders[other] == 0:
                child = other
                vias[child] = edge
            elif edge != via and orders[other] < low:
                low = orders[other]
        cursors[node] = cursor
        lows[node] = low
        if child != -1:
            order += 1
            orders[child] = lows[child] = order
            selected_nbs[child] = domains[child, DOMAIN_MIN]
            cursors[child] = offsets[child]
            parents[child] = node
            node = child
            continue
        if via == NO_EDGE:
            return new_edge_nb
        # back from the node: is its parent, or the edge between them, on all the paths to the selected nodes below?
        parent = parents[node]
        lows[parent] = min(lows[parent], low)
        if selected_nbs[node] > 0:
            selected_nbs[parent] += selected_nbs[node]
            if low >= orders[parent]:
                domains[parent, DOMAIN_MIN] = 1
            if low > orders[parent]:
                domains[node, DOMAIN_MIN] = 1
                new_edge_nb += 1 - edges[via, DOMAIN_MIN]
                edges[via, DOMAIN_MIN] = 1
        node = parent


@njit(cache=True, inline="always")
def explain_subgraph(
    domains: NDArray, parameters: NDArray, is_tree: bool, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of connected or tree, by the rules of the propagator on the bounds that the call
    read.

    - An end of a selected edge: this edge. An edge with an impossible end: this end.
    - A cycle: the selected edges of the shortest path between the two ends.
    - Two parts of the graph that no possible edge connects: a selected node, or a selected edge, in each part, and the
      cut around one of them, that is the impossible nodes and edges at its border. When the literal selects a node (or
      an edge), the parts are those of the graph without this node (or edge). When it removes one, it is in one of the
      two parts, and this part needs no selected node.
    - The last possible node: all the other nodes.

    The cut is around the part with the smallest border.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the number of nodes, then the two ends of the edges
    :type parameters: NDArray
    :param is_tree: whether the subgraph has no cycle
    :type is_tree: bool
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
    node_nb = int(parameters[0])
    edge_nb = len(domains) - node_nb
    edges = domains[node_nb:]
    ends = parameters[1 : 1 + edge_nb]
    others = parameters[1 + edge_nb : 1 + 2 * edge_nb]
    selects = var_idx >= 0 and side == DOMAIN_MIN
    removes = var_idx >= 0 and side == DOMAIN_MAX
    the_node = var_idx if var_idx < node_nb else -1
    the_edge = var_idx - node_nb if var_idx >= node_nb else -1
    # the ends of the edges
    if removes and the_edge >= 0:
        for node in (ends[the_edge], others[the_edge]):
            if domains[node, DOMAIN_MAX] == 0:
                return write_literal(out, 0, node, DOMAIN_MAX, 0)
    for edge in range(edge_nb):
        if edges[edge, DOMAIN_MIN] == 1:
            for node in (ends[edge], others[edge]):
                if selects and node == the_node:
                    return write_literal(out, 0, node_nb + edge, DOMAIN_MIN, 1)
                if var_idx < 0 and domains[node, DOMAIN_MAX] == 0:
                    row = write_literal(out, 0, node_nb + edge, DOMAIN_MIN, 1)
                    return write_literal(out, row, node, DOMAIN_MAX, 0)
    scratch = np.zeros((4, node_nb), dtype=np.int32)
    roots = scratch[0]
    for node in range(node_nb):
        roots[node] = node
    if is_tree and (var_idx < 0 or (removes and the_edge >= 0)):
        row = _write_cycle(edges, ends, others, roots, the_edge, out)
        if row >= 0:
            return row
        for node in range(node_nb):
            roots[node] = node
    # the parts of the graph, without the node or the edge that the literal selects
    cut_node = the_node if selects else -1
    cut_edge = the_edge if selects else -1
    for edge in range(edge_nb):
        x, y = ends[edge], others[edge]
        if (
            edges[edge, DOMAIN_MAX] == 1
            and domains[x, DOMAIN_MAX] == 1
            and domains[y, DOMAIN_MAX] == 1
            and edge != cut_edge
            and x != cut_node
            and y != cut_node
        ):
            roots[find_root(roots, x)] = find_root(roots, y)
    witnesses = scratch[1]  # for each part, 1 + a variable that is true: a node, or an edge when there is none
    border_szs = scratch[2]
    for edge in range(edge_nb):
        x, y = ends[edge], others[edge]
        if edges[edge, DOMAIN_MIN] == 1:
            witnesses[find_root(roots, x)] = 1 + node_nb + edge
        if x != cut_node and y != cut_node and edge != cut_edge and find_root(roots, x) != find_root(roots, y):
            border_szs[find_root(roots, x)] += 1
            border_szs[find_root(roots, y)] += 1
    for node in range(node_nb):
        if domains[node, DOMAIN_MIN] == 1 and node != cut_node:
            witnesses[find_root(roots, node)] = 1 + node
    target = -1  # the part of what the literal removes
    if removes:
        target = find_root(roots, the_node if the_node >= 0 else ends[the_edge])
    part = target
    witness_nb = 0
    for node in range(node_nb):
        if node != target and witnesses[node] != 0:
            witness_nb += 1
            if part == -1 or border_szs[node] < border_szs[part]:
                part = node
    if witness_nb >= (1 if removes else 2):
        row = 0
        if part != target:
            row = write_literal(out, row, witnesses[part] - 1, DOMAIN_MIN, 1)
        for node in range(node_nb):  # none when the part is not that of a removed node: the others are not selected
            if node != part and witnesses[node] != 0:
                row = write_literal(out, row, witnesses[node] - 1, DOMAIN_MIN, 1)
                break
        written = scratch[3]
        for edge in range(edge_nb):
            x, y = ends[edge], others[edge]
            if x == cut_node or y == cut_node or edge == cut_edge:
                continue
            if (find_root(roots, x) == part) == (find_root(roots, y) == part):
                continue
            outside = y if find_root(roots, x) == part else x
            if domains[outside, DOMAIN_MAX] == 1:
                row = write_literal(out, row, node_nb + edge, DOMAIN_MAX, 0)
            elif written[outside] == 0:
                written[outside] = 1
                row = write_literal(out, row, outside, DOMAIN_MAX, 0)
        return row
    if not removes and the_edge == -1:  # the last possible node, or none
        row = 0
        for node in range(node_nb):
            if node != the_node:
                if domains[node, DOMAIN_MAX] == 1:
                    return explain_naive(domains, parameters, var_idx, side, value, out)
                row = write_literal(out, row, node, DOMAIN_MAX, 0)
        return row
    return explain_naive(domains, parameters, var_idx, side, value, out)


@njit(cache=True, inline="always")
def _write_cycle(edges: NDArray, ends: NDArray, others: NDArray, roots: NDArray, the_edge: int, out: NDArray) -> int:
    """
    Writes the selected edges of the shortest path between the two ends of an edge, or of a shortest cycle through the
    first selected edge that makes one.

    :param edges: the bounds of the edges that the call read
    :type edges: NDArray
    :param ends: the first end of each edge
    :type ends: NDArray
    :param others: the second end of each edge
    :type others: NDArray
    :param roots: each node, as its own representative: the function changes it
    :type roots: NDArray
    :param the_edge: the edge that the literal removes, -1 for a failure
    :type the_edge: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out, 0 for a loop, which the constraint alone removes, and -1 for no path
    :rtype: int
    """
    node_nb = len(roots)
    row = 0
    if the_edge == -1:
        for edge in range(len(edges)):
            if edges[edge, DOMAIN_MIN] == 1:
                x_root, y_root = find_root(roots, ends[edge]), find_root(roots, others[edge])
                if x_root == y_root:
                    the_edge = edge
                    row = write_literal(out, row, node_nb + edge, DOMAIN_MIN, 1)
                    break
                roots[x_root] = y_root
        if the_edge == -1:
            return -1
    source, sink = ends[the_edge], others[the_edge]
    offsets = np.empty(node_nb + 1, dtype=np.int32)
    links = np.empty(4 * len(edges), dtype=np.int32)
    build_graph(node_nb, ends, others, offsets, links)
    vias = np.full(node_nb, -1, dtype=np.int32)  # the edge that reaches each node
    queue = np.empty(node_nb, dtype=np.int32)
    queue[0] = source
    head, tail = 0, 1
    while head < tail and vias[sink] == -1 and sink != source:
        node = queue[head]
        head += 1
        for idx in range(offsets[node], offsets[node + 1]):
            edge, other = links[2 * idx], links[2 * idx + 1]
            if edge != the_edge and edges[edge, DOMAIN_MIN] == 1 and vias[other] == -1 and other != source:
                vias[other] = edge
                queue[tail] = other
                tail += 1
    if sink != source and vias[sink] == -1:
        return -1
    node = sink
    while node != source:
        row = write_literal(out, row, node_nb + vias[node], DOMAIN_MIN, 1)
        node = ends[vias[node]] ^ others[vias[node]] ^ node
    return row
