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

import numpy as np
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
from nucs.propagators.explanations import INT32_MAX, INT32_MIN, write_kept_bounds, write_literal

# what scan_fixed_successors finds in the fixed successors of a box
CHAINS_OPEN = 0  # fixed chains only: the rules of _excluded apply
CHAINS_CIRCUIT = 1  # a fixed circuit over each node
CHAINS_SELF_LOOP = 2  # a node fixed to itself
CHAINS_SHARED_SUCCESSOR = 3  # two nodes fixed to the same successor
CHAINS_SHORT_CYCLE = 4  # a fixed cycle over fewer than all the nodes


def get_complexity_circuit_chains(n: int, parameters: NDArray) -> int:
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


def get_state_circuit_chains(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of this propagator's state block: scratch space for the fixed predecessors, the chain starts
    and the nodes the chain walks have visited, which compute_domains_circuit_chains would otherwise allocate on
    every call.

    Every cell is fully overwritten before it is read, so the whole block is untrailed scratch.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (0, 3n)
    :rtype: tuple[int, int]
    """
    return 0, 3 * n


@njit(cache=True)
def get_triggers_circuit_chains(n: int, variable: int, parameters: NDArray) -> int:
    """
    Returns the triggers for this propagator: a bound can land on a label the fixed successors rule out without any
    successor becoming fixed, so every bound change counts.

    :param n: the number of variables
    :type n: int
    :param variable: the variable, unused here
    :type variable: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    return EVENT_MASK_MIN_MAX


@njit(cache=True)
def compute_domains_circuit_chains(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Enforces that the successors form a single circuit, in O(n), from what the fixed successors rule out.

    The i-th variable is the successor of node i and takes the label ``offset + j`` of a node j. A successor bound is
    moved past a label that cannot follow node i:

    - i itself, a self-loop being a sub-cycle;
    - a node whose predecessor is fixed to another node;
    - when i ends a fixed chain spanning fewer than all the nodes, the chain's start, which would close it.

    A fixed cycle over fewer than all the nodes fails the propagator. Only a newly fixed successor changes what the
    rules rule out, so they are repeated until a pass fixes none, which makes the propagator idempotent.

    It wakes on any bound change, not only on a fixed successor: a chain's start or a node with
    a fixed predecessor can become a bound without anything being fixed. Bounding each node's position on the tour
    by its distance from node 0, as MiniZinc's order-variable decomposition does, was measured to prune beyond these
    rules in at most 0.5% of calls on real inputs, for several times the cost, and is not done.

    :param domains: the domains of the successors
    :type domains: NDArray
    :param parameters: the node label offset, parameters[0]
    :type parameters: NDArray
    :param prop_state: this propagator's state block: scratch for fixed predecessors, chain starts and visited nodes
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains)
    offset = int(parameters[0])
    fixed_pred = prop_state[0:n]  # 1 + the fixed predecessor of each node, or 0
    chain_start = prop_state[n : 2 * n]  # 1 + the start a fixed chain's end cannot close onto, or 0
    visited = prop_state[2 * n : 3 * n]
    for i in range(n):
        domains[i, DOMAIN_MIN] = max(domains[i, DOMAIN_MIN], offset)
        domains[i, DOMAIN_MAX] = min(domains[i, DOMAIN_MAX], offset + n - 1)
        if domains[i, DOMAIN_MIN] > domains[i, DOMAIN_MAX]:
            return PROP_INCONSISTENCY
    if n == 1:
        return PROP_ENTAILMENT
    while True:
        scan, _, _ = scan_fixed_successors(domains, offset, fixed_pred, chain_start, visited)
        if scan == CHAINS_CIRCUIT:
            return PROP_ENTAILMENT
        if scan != CHAINS_OPEN:
            return PROP_INCONSISTENCY
        newly_fixed = False
        for i in range(n):
            lo = domains[i, DOMAIN_MIN]
            hi = domains[i, DOMAIN_MAX]
            if lo == hi:
                continue
            while lo <= hi and _excluded(i, lo - offset, fixed_pred, chain_start):
                lo += 1
            while lo <= hi and _excluded(i, hi - offset, fixed_pred, chain_start):
                hi -= 1
            if lo > hi:
                return PROP_INCONSISTENCY
            domains[i, DOMAIN_MIN] = lo
            domains[i, DOMAIN_MAX] = hi
            if lo == hi:
                newly_fixed = True
        if not newly_fixed:
            return PROP_CONSISTENCY


@njit(cache=True)
def _excluded(i: int, j: int, fixed_pred: NDArray, chain_start: NDArray) -> bool:
    """
    Returns whether the fixed successors rule out node j as the successor of node i.

    :param i: the node
    :type i: int
    :param j: the candidate successor
    :type j: int
    :param fixed_pred: 1 + the fixed predecessor of each node, or 0
    :type fixed_pred: NDArray
    :param chain_start: 1 + the start each fixed chain's end cannot close onto, or 0
    :type chain_start: NDArray

    :return: True when j cannot follow i
    :rtype: bool
    """
    return j == i or (fixed_pred[j] != 0 and fixed_pred[j] != i + 1) or chain_start[i] == j + 1


@njit(cache=True, inline="always")
def scan_fixed_successors(
    domains: NDArray, offset: int, fixed_pred: NDArray, chain_start: NDArray, visited: NDArray
) -> tuple[int, int, int]:
    """
    Finds the fixed predecessor of each node and the start of each fixed chain, or the fixed successors that make
    the box fail or make the circuit complete.

    The propagator and its explanation use this scan, so that the two see the same rules.

    :param domains: the domains of the successors, inside [offset, offset + n - 1]
    :type domains: NDArray
    :param offset: the label of node 0
    :type offset: int
    :param fixed_pred: gets 1 + the fixed predecessor of each node, or 0
    :type fixed_pred: NDArray
    :param chain_start: gets 1 + the start that the end of a fixed chain cannot close onto, or 0
    :type chain_start: NDArray
    :param visited: scratch for the nodes that the walks reach
    :type visited: NDArray

    :return: a CHAINS_* value, and two nodes: the self-loop, the two nodes that share a successor, a node of the short
             cycle or of the circuit, -1 for CHAINS_OPEN
    :rtype: tuple[int, int, int]
    """
    n = len(domains)
    for i in range(n):
        fixed_pred[i] = 0
        chain_start[i] = 0
        visited[i] = 0
    for i in range(n):
        if domains[i, DOMAIN_MIN] == domains[i, DOMAIN_MAX]:
            j = domains[i, DOMAIN_MIN] - offset
            if j == i:
                return CHAINS_SELF_LOOP, i, i
            if fixed_pred[j] != 0:
                return CHAINS_SHARED_SUCCESSOR, fixed_pred[j] - 1, i
            fixed_pred[j] = i + 1
    # walk each fixed chain from its start: its end cannot close it unless it spans every node
    for start in range(n):
        if fixed_pred[start] != 0 or domains[start, DOMAIN_MIN] != domains[start, DOMAIN_MAX]:
            continue
        visited[start] = 1
        end = start
        length = 0
        while domains[end, DOMAIN_MIN] == domains[end, DOMAIN_MAX]:
            end = domains[end, DOMAIN_MIN] - offset
            visited[end] = 1
            length += 1
        if length < n - 1:
            chain_start[end] = start + 1
    # a fixed node no chain walk reached lies on a fixed cycle, which must span every node
    for i in range(n):
        if visited[i] == 0 and domains[i, DOMAIN_MIN] == domains[i, DOMAIN_MAX]:
            j = i
            length = 0
            while True:
                visited[j] = 1
                j = domains[j, DOMAIN_MIN] - offset
                length += 1
                if j == i:
                    break
            if length < n:
                return CHAINS_SHORT_CYCLE, i, i
            return CHAINS_CIRCUIT, i, i
    return CHAINS_OPEN, -1, -1


@njit(cache=True)
def explain_circuit_chains(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of the circuit constraint (design/proposals/lcg.md, 5.3) by the rules of the
    propagator on the bounds that the call read, else by deletion.

    A label j is not a possible successor of node i for one of these reasons:

    - it is not a label of a node, or j is i: the constraint alone gives this, with no literal;
    - the predecessor of j is fixed to another node k: the two literals that fix k;
    - i is the end of a fixed chain that starts at j and does not span each node: the literals that fix the chain.

    [x_i >= v] is explained by [x_i >= lo], where lo is the lower bound that the call read, and by the reason of each
    label in [lo, v - 1]; [x_i <= v] is the same on the other side. A failure is explained by a node fixed to itself,
    by two nodes fixed to the same successor, by a fixed cycle that does not span each node, or by a node whose
    labels have no possible successor.

    The propagator loops in one call until a pass fixes no new successor. A literal or a failure that a later pass
    gives can depend on a successor that the call fixed, which the bounds that the call read do not show. Such a
    literal or failure is explained by deletion (_explain_circuit_chains_by_deletion). The explanation allocates its
    scratch: the signature of the explain functions gives no state.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the label of node 0, parameters[0]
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
    n = len(domains)
    offset = int(parameters[0])
    if var_idx >= 0 and (value <= offset if side == DOMAIN_MIN else value >= offset + n - 1):
        return 0  # a label of a node: the constraint alone gives the literal
    if var_idx < 0:
        for k in range(n):
            if domains[k, DOMAIN_MIN] > offset + n - 1:
                return write_literal(out, 0, k, DOMAIN_MIN, offset + n)
            if domains[k, DOMAIN_MAX] < offset:
                return write_literal(out, 0, k, DOMAIN_MAX, offset - 1)
    if n == 1:
        return _explain_circuit_chains_by_deletion(domains, parameters, var_idx, side, value, out)
    box = domains.copy()
    for k in range(n):
        box[k, DOMAIN_MIN] = max(box[k, DOMAIN_MIN], offset)
        box[k, DOMAIN_MAX] = min(box[k, DOMAIN_MAX], offset + n - 1)
    scratch = np.zeros((4, n), dtype=np.int64)
    fixed_pred = scratch[0]
    chain_start = scratch[1]
    written = scratch[3]
    scan, a, b = scan_fixed_successors(box, offset, fixed_pred, chain_start, scratch[2])
    if var_idx < 0:
        if scan == CHAINS_SELF_LOOP:
            return _write_fixed_successor(domains, a, written, out, 0)
        if scan == CHAINS_SHARED_SUCCESSOR:
            row = _write_fixed_successor(domains, a, written, out, 0)
            return _write_fixed_successor(domains, b, written, out, row)
        if scan == CHAINS_SHORT_CYCLE:
            row = 0
            node = a
            while True:
                row = _write_fixed_successor(domains, node, written, out, row)
                node = box[node, DOMAIN_MIN] - offset
                if node == a:
                    return row
        if scan == CHAINS_OPEN:
            for i in range(n):
                if box[i, DOMAIN_MIN] != box[i, DOMAIN_MAX] and _labels_excluded(
                    box, offset, i, box[i, DOMAIN_MIN], box[i, DOMAIN_MAX], fixed_pred, chain_start
                ):
                    row = _write_own_bound(domains, offset, i, DOMAIN_MIN, out, 0)
                    row = _write_own_bound(domains, offset, i, DOMAIN_MAX, out, row)
                    return _write_exclusions(
                        domains, box, offset, i, box[i, DOMAIN_MIN], box[i, DOMAIN_MAX], fixed_pred, written, out, row
                    )
    elif scan == CHAINS_OPEN:
        if side == DOMAIN_MIN:
            first, last = box[var_idx, DOMAIN_MIN], value - 1
        else:
            first, last = value + 1, box[var_idx, DOMAIN_MAX]
        if _labels_excluded(box, offset, var_idx, first, last, fixed_pred, chain_start):
            row = _write_own_bound(domains, offset, var_idx, side, out, 0)
            return _write_exclusions(domains, box, offset, var_idx, first, last, fixed_pred, written, out, row)
    return _explain_circuit_chains_by_deletion(domains, parameters, var_idx, side, value, out)


@njit(cache=True)
def _explain_circuit_chains_by_deletion(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, by deletion, as explain_mul_eq does: from the bounds that the call read, each
    bound in turn is widened to the bound of int32, and stays widened when one call of the propagator on the box still
    fails, or still sets the literal. The call itself is the test, thus the loop of the propagator in one call needs
    no special case. It calls the propagator 2n times.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the label of node 0, parameters[0]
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
    n = len(domains)
    box = domains.copy()
    work = np.empty_like(box)
    state = np.zeros(3 * n, dtype=np.int32)
    for i in range(n):
        for bound_side in (DOMAIN_MIN, DOMAIN_MAX):
            bound = box[i, bound_side]
            box[i, bound_side] = INT32_MIN if bound_side == DOMAIN_MIN else INT32_MAX
            if not _circuit_chains_forces(box, work, parameters, state, var_idx, side, value):
                box[i, bound_side] = bound
    return write_kept_bounds(box, out)


@njit(cache=True, inline="always")
def _circuit_chains_forces(
    box: NDArray, work: NDArray, parameters: NDArray, state: NDArray, var_idx: int, side: int, value: int
) -> bool:
    """
    Tells whether one call of the propagator on a box fails, or sets a literal.

    :param box: the bounds of the successors
    :type box: NDArray
    :param work: a scratch array of the shape of box, which the call writes
    :type work: NDArray
    :param parameters: the label of node 0, parameters[0]
    :type parameters: NDArray
    :param state: a state block of the propagator
    :type state: NDArray
    :param var_idx: the variable of the literal, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int

    :return: True when the call fails, or sets the literal
    :rtype: bool
    """
    work[:] = box
    if compute_domains_circuit_chains(work, parameters, state) == PROP_INCONSISTENCY:
        return True
    if var_idx < 0:
        return False
    if side == DOMAIN_MIN:
        return work[var_idx, DOMAIN_MIN] >= value
    return work[var_idx, DOMAIN_MAX] <= value


@njit(cache=True, inline="always")
def _labels_excluded(
    box: NDArray, offset: int, i: int, first: int, last: int, fixed_pred: NDArray, chain_start: NDArray
) -> bool:
    """
    Tells whether the fixed successors of a box rule out each label in [first, last] as the successor of node i.

    :param box: the bounds of the successors, inside [offset, offset + n - 1]
    :type box: NDArray
    :param offset: the label of node 0
    :type offset: int
    :param i: the node
    :type i: int
    :param first: the first label
    :type first: int
    :param last: the last label
    :type last: int
    :param fixed_pred: 1 + the fixed predecessor of each node, or 0
    :type fixed_pred: NDArray
    :param chain_start: 1 + the start each fixed chain's end cannot close onto, or 0
    :type chain_start: NDArray

    :return: True when no label in [first, last] can follow node i
    :rtype: bool
    """
    for label in range(max(first, offset), min(last, offset + len(box) - 1) + 1):
        if not _excluded(i, label - offset, fixed_pred, chain_start):
            return False
    return True


@njit(cache=True, inline="always")
def _write_exclusions(
    domains: NDArray,
    box: NDArray,
    offset: int,
    i: int,
    first: int,
    last: int,
    fixed_pred: NDArray,
    written: NDArray,
    out: NDArray,
    row: int,
) -> int:
    """
    Writes why each label in [first, last] cannot follow node i: the literals that fix the predecessor of the label,
    or that fix the chain from the label to i.

    :param domains: the bounds that the call read, which give the values of the literals
    :type domains: NDArray
    :param box: the same bounds inside [offset, offset + n - 1]
    :type box: NDArray
    :param offset: the label of node 0
    :type offset: int
    :param i: the node
    :type i: int
    :param first: the first label
    :type first: int
    :param last: the last label
    :type last: int
    :param fixed_pred: 1 + the fixed predecessor of each node, or 0
    :type fixed_pred: NDArray
    :param written: 1 for each node whose literals are in out
    :type written: NDArray
    :param out: the explanation
    :type out: NDArray
    :param row: the next row of out
    :type row: int

    :return: the next row of out
    :rtype: int
    """
    for label in range(max(first, offset), min(last, offset + len(box) - 1) + 1):
        j = label - offset
        if j == i:
            continue
        if fixed_pred[j] != 0 and fixed_pred[j] != i + 1:
            row = _write_fixed_successor(domains, fixed_pred[j] - 1, written, out, row)
            continue
        node = j  # i is the end of the fixed chain that starts at j
        while node != i:
            row = _write_fixed_successor(domains, node, written, out, row)
            node = box[node, DOMAIN_MIN] - offset
    return row


@njit(cache=True, inline="always")
def _write_own_bound(domains: NDArray, offset: int, i: int, side: int, out: NDArray, row: int) -> int:
    """
    Writes the bound of node i that the call read, when the constraint alone does not give it.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param offset: the label of node 0
    :type offset: int
    :param i: the node
    :type i: int
    :param side: DOMAIN_MIN or DOMAIN_MAX
    :type side: int
    :param out: the explanation
    :type out: NDArray
    :param row: the next row of out
    :type row: int

    :return: the next row of out
    :rtype: int
    """
    if side == DOMAIN_MIN:
        if domains[i, DOMAIN_MIN] > offset:
            return write_literal(out, row, i, DOMAIN_MIN, domains[i, DOMAIN_MIN])
    elif domains[i, DOMAIN_MAX] < offset + len(domains) - 1:
        return write_literal(out, row, i, DOMAIN_MAX, domains[i, DOMAIN_MAX])
    return row


@njit(cache=True, inline="always")
def _write_fixed_successor(domains: NDArray, node: int, written: NDArray, out: NDArray, row: int) -> int:
    """
    Writes the two literals that fix the successor of a node, once for each node.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param node: the node
    :type node: int
    :param written: 1 for each node whose literals are in out
    :type written: NDArray
    :param out: the explanation
    :type out: NDArray
    :param row: the next row of out
    :type row: int

    :return: the next row of out
    :rtype: int
    """
    if written[node] != 0:
        return row
    written[node] = 1
    row = write_literal(out, row, node, DOMAIN_MIN, domains[node, DOMAIN_MIN])
    return write_literal(out, row, node, DOMAIN_MAX, domains[node, DOMAIN_MAX])
