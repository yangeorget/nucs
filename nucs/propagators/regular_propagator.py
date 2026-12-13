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
from nucs.propagators.explanations import explain_naive, write_literal


def get_complexity_regular(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables (the sequence length)
    :type n: int
    :param parameters: the DFA description, starting with the state count and the symbol count
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    q = int(parameters[0])
    s = int(parameters[1])
    return n * q * s


REGULAR_FAR = 1 << 30  # the distance of a state with no word from the initial state, or to acceptance

STATE_REPORT = 0  # the engine's change-report cell, which must be the first cell of the hint suffix
STATE_STAMP = 1  # which call the reachability marks below belong to
STATE_REACH = 2  # the forward layer marks, then the backward ones, (length + 1) * (q_nb + 1) of each
# then the supported-symbol bounds, one pair per position, collected by the backward pass itself


def get_state_regular(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of this propagator's state block: the change-report cell, a call stamp, and the two
    layered-graph reachability tables this propagator used to allocate with np.zeros on every call.

    The tables are marked rather than cleared. Each call takes the next stamp and writes it where it used
    to write a 1; a cell holding any other stamp reads as unreachable, so the O(length * q) clearing a
    fresh np.zeros used to provide for free is not needed at all -- which is the larger half of what the
    allocation was costing. The whole block is an untrailed hint: a stale mark is one that does not match
    the current stamp, so staleness is what makes the scheme work rather than something to restore.

    :param n: the number of variables in the sequence
    :type n: int
    :param parameters: the automaton, whose first entry is the number of states
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (0, 2 + 2 * (n + 1) * (Q + 1) + 2n)
    :rtype: tuple[int, int]
    """
    q_nb = int(parameters[0])
    return 0, 2 + 2 * (n + 1) * (q_nb + 1) + 2 * n


@njit(cache=True)
def get_triggers_regular(n: int, variable: int, parameters: NDArray) -> int:
    """
    Triggered whenever a bound of a sequence variable changes.

    :param n: the number of variables
    :type n: int
    :param variable: the variable index, unused here
    :type variable: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    return EVENT_MASK_MIN_MAX


def is_vacuous_regular(n: int, parameters: Sequence[int], domains: Sequence[tuple[int, int]]) -> bool:
    """
    Returns whether the automaton and the initial domains make the constraint vacuous.

    An automaton whose transition function is total and whose every state accepts reads any word over its
    alphabet into an accepting state, so it rejects nothing. That alone is not enough: the propagator also
    keeps each variable inside the alphabet, dropping any value outside 1..S, so it still filters when a
    domain reaches beyond it. The domains are therefore required to lie within the alphabet already -- which
    holds for the whole search, since domains only shrink.

    Accepting states are required of every state rather than of the reachable ones only, which is sufficient
    and costs a single pass.

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the DFA description
    :type parameters: Sequence[int]
    :param domains: the initial domains of the sequence variables, as (min, max) pairs
    :type domains: Sequence[tuple[int, int]]

    :return: True when no assignment can violate the constraint
    :rtype: bool
    """
    q_nb = parameters[0]
    s_nb = parameters[1]
    q0 = parameters[2]
    if q0 < 1 or q0 > q_nb:  # an unusable initial state is not something to reason about here
        return False
    for domain_min, domain_max in domains:
        if domain_min < 1 or domain_max > s_nb:
            return False
    for transition in range(q_nb * s_nb):
        if parameters[3 + transition] == 0:  # a missing transition rejects that symbol
            return False
    acc_off = 3 + q_nb * s_nb
    for q in range(q_nb):
        if not parameters[acc_off + q]:
            return False
    return True


@njit(cache=True)
def compute_domains_regular(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements the regular constraint: the sequence of variables must be accepted by a deterministic finite
    automaton.

    ``parameters = [Q, S, q0, d_0, ..., d_{Q*S-1}, a_0, ..., a_{Q-1}]`` where Q is the number of states
    (numbered 1..Q), S the number of symbols (the values 1..S), q0 the initial state, ``d[(q-1)*S + (v-1)]``
    the state reached from state q on symbol v (0 meaning no transition), and ``a[q-1]`` whether state q is
    accepting.

    Filtering follows Pesant's layered graph: a forward pass computes the states reachable at each position and
    a backward pass the states from which acceptance is still reachable; a symbol is kept only when some
    forward-reachable state reads it into a state that can still accept. On the interval domains only a bound
    can be pruned, which is exact for a binary alphabet (no interior value to remove).

    :param domains: the domains of the sequence variables
    :type domains: NDArray
    :param parameters: the DFA description, as above
    :type parameters: NDArray
    :param prop_state: this propagator's state block, whose first cell is the change report
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    length = len(domains)
    q_nb = parameters[0]
    s_nb = parameters[1]
    q0 = parameters[2]
    acc_off = 3 + q_nb * s_nb
    if length == 0:
        return PROP_ENTAILMENT if parameters[acc_off + (q0 - 1)] else PROP_INCONSISTENCY
    row = q_nb + 1
    fwd_off = STATE_REACH
    bwd_off = STATE_REACH + (length + 1) * row
    sup_min_off = STATE_REACH + 2 * (length + 1) * row
    sup_max_off = sup_min_off + length
    stamp = prop_state[STATE_STAMP] + 1
    if stamp <= 0:  # the stamp has run out of int32: clear once and start again
        prop_state[STATE_REACH:] = 0
        stamp = 1
    prop_state[STATE_STAMP] = stamp
    # forward reachability
    prop_state[fwd_off + q0] = stamp
    for i in range(length):
        var = domains[i]
        fwd_base = fwd_off + i * row
        next_base = fwd_base + row
        for q in range(1, q_nb + 1):
            if prop_state[fwd_base + q] == stamp:
                for v in range(max(1, var[DOMAIN_MIN]), min(s_nb, var[DOMAIN_MAX]) + 1):
                    nq = parameters[3 + (q - 1) * s_nb + (v - 1)]
                    if nq != 0:
                        prop_state[next_base + nq] = stamp
    # backward reachability, and the supported symbols in the same sweep. A symbol v is supported at
    # position i exactly when some forward-reachable q reads it into a state that still accepts -- which is
    # the pair (q, v) this loop is already visiting, so collecting the support bounds here costs only the
    # early exit, and only for the states that are forward-reachable. It replaces a separate pass that
    # re-derived the same thing per candidate bound, and that pass was 64% of this propagator's model.
    last_base = bwd_off + length * row
    for q in range(1, q_nb + 1):
        if parameters[acc_off + (q - 1)]:
            prop_state[last_base + q] = stamp
    for i in range(length - 1, -1, -1):
        var = domains[i]
        lo = max(1, var[DOMAIN_MIN])
        hi = min(s_nb, var[DOMAIN_MAX])
        bwd_base = bwd_off + i * row
        next_base = bwd_base + row
        fwd_base = fwd_off + i * row
        sup_min = s_nb + 1
        sup_max = 0
        for q in range(1, q_nb + 1):
            forward = prop_state[fwd_base + q] == stamp
            marked = False
            for v in range(lo, hi + 1):
                nq = parameters[3 + (q - 1) * s_nb + (v - 1)]
                if nq != 0 and prop_state[next_base + nq] == stamp:
                    if not marked:
                        prop_state[bwd_base + q] = stamp
                        marked = True
                    if not forward:
                        break  # q cannot start a path here, so it supports nothing; bwd is all it gives
                    sup_min = min(sup_min, v)
                    sup_max = max(sup_max, v)
        prop_state[sup_min_off + i] = sup_min
        prop_state[sup_max_off + i] = sup_max
    if prop_state[bwd_off + q0] != stamp:
        return PROP_INCONSISTENCY  # the initial state cannot reach acceptance
    # prune each variable's bounds to the supported symbols the sweep above recorded
    changed = False
    for i in range(length):
        new_min = prop_state[sup_min_off + i]
        new_max = prop_state[sup_max_off + i]
        if new_min > new_max:
            return PROP_INCONSISTENCY
        var = domains[i]
        if new_min != var[DOMAIN_MIN] or new_max != var[DOMAIN_MAX]:
            var[DOMAIN_MIN] = new_min
            var[DOMAIN_MAX] = new_max
            changed = True
    ground_nb = 0
    for i in range(length):
        if domains[i, DOMAIN_MIN] == domains[i, DOMAIN_MAX]:
            ground_nb += 1
    if ground_nb == length:
        return PROP_ENTAILMENT  # a single accepted word remains
    if not changed:
        prop_state[STATE_REPORT] = 0  # nothing written: the engine can skip the write-back scan
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def regular_transition(parameters: NDArray, s_nb: int, q: int, v: int) -> int:
    """
    Returns the state that the automaton reaches from a state on a symbol.

    :param parameters: the DFA description
    :type parameters: NDArray
    :param s_nb: the number of symbols
    :type s_nb: int
    :param q: the state, from 1 to Q
    :type q: int
    :param v: the symbol, from 1 to S
    :type v: int

    :return: the next state, 0 when there is no transition
    :rtype: int
    """
    return parameters[3 + (q - 1) * s_nb + (v - 1)]


@njit(cache=True, inline="always")
def regular_predecessors(parameters: NDArray, pred_start: NDArray, pred_fill: NDArray, pred: NDArray) -> None:
    """
    Groups the transitions by their next state, by a counting sort.

    :param parameters: the DFA description
    :type parameters: NDArray
    :param pred_start: Q + 2 cells; the transitions into the state t get the cells pred_start[t] to
                       pred_start[t + 1] - 1 of pred
    :type pred_start: NDArray
    :param pred_fill: Q + 1 cells of scratch
    :type pred_fill: NDArray
    :param pred: two rows of Q * S cells, which get the state and the symbol of each transition
    :type pred: NDArray
    """
    q_nb = parameters[0]
    s_nb = parameters[1]
    pred_start[:] = 0
    for q in range(1, q_nb + 1):
        for v in range(1, s_nb + 1):
            nq = regular_transition(parameters, s_nb, q, v)
            if nq != 0:
                pred_start[nq + 1] += 1
    for q in range(1, q_nb + 2):
        pred_start[q] += pred_start[q - 1]
    pred_fill[:] = pred_start[: q_nb + 1]
    for q in range(1, q_nb + 1):
        for v in range(1, s_nb + 1):
            nq = regular_transition(parameters, s_nb, q, v)
            if nq != 0:
                pred[0, pred_fill[nq]] = q
                pred[1, pred_fill[nq]] = v
                pred_fill[nq] += 1


@njit(cache=True, inline="always")
def regular_distances(parameters: NDArray, pred_start: NDArray, pred: NDArray, queue: NDArray, dist: NDArray) -> None:
    """
    Computes, for each state, the length of the shortest word from the initial state to it, and from it to an
    accepting state, over the whole alphabet. A state farther than j from the initial state is unreachable at the
    layer j whatever the bounds are, thus an explanation needs no literal to keep it dead.

    :param parameters: the DFA description
    :type parameters: NDArray
    :param pred_start: the start of the transitions into each state, from regular_predecessors
    :type pred_start: NDArray
    :param pred: the transitions grouped by their next state, from regular_predecessors
    :type pred: NDArray
    :param queue: Q + 1 cells of scratch
    :type queue: NDArray
    :param dist: two rows of Q + 1 cells, which get the distances from the initial state and to acceptance; a state
                 with no such word gets REGULAR_FAR
    :type dist: NDArray
    """
    q_nb = parameters[0]
    s_nb = parameters[1]
    acc_off = 3 + q_nb * s_nb
    dist[:, :] = REGULAR_FAR
    q0 = parameters[2]
    dist[0, q0] = 0
    queue[0] = q0
    head = 0
    tail = 1
    while head < tail:
        q = queue[head]
        head += 1
        for v in range(1, s_nb + 1):
            nq = regular_transition(parameters, s_nb, q, v)
            if nq != 0 and dist[0, nq] == REGULAR_FAR:
                dist[0, nq] = dist[0, q] + 1
                queue[tail] = nq
                tail += 1
    tail = 0
    for q in range(1, q_nb + 1):
        if parameters[acc_off + q - 1]:
            dist[1, q] = 0
            queue[tail] = q
            tail += 1
    head = 0
    while head < tail:
        q = queue[head]
        head += 1
        for k in range(pred_start[q], pred_start[q + 1]):
            p = pred[0, k]
            if dist[1, p] == REGULAR_FAR:
                dist[1, p] = dist[1, q] + 1
                queue[tail] = p
                tail += 1


@njit(cache=True, inline="always")
def mark_regular_reachable(
    domains: NDArray,
    parameters: NDArray,
    fwd_end: int,
    bwd_start: int,
    pred_start: NDArray,
    pred: NDArray,
    lists: NDArray,
    reach: NDArray,
) -> None:
    """
    Marks the states that the initial state reaches at the layers 0 to fwd_end, and the states that reach an accepting
    state from the layers bwd_start to n, with the bounds that the call read, as the propagator does. The marks of a
    layer come from the list of the marked states of the layer next to it.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the DFA description
    :type parameters: NDArray
    :param fwd_end: the last layer of the forward marks
    :type fwd_end: int
    :param bwd_start: the first layer of the backward marks
    :type bwd_start: int
    :param pred_start: the start of the transitions into each state, from regular_predecessors
    :type pred_start: NDArray
    :param pred: the transitions grouped by their next state, from regular_predecessors
    :type pred: NDArray
    :param lists: two rows of Q + 1 cells of scratch
    :type lists: NDArray
    :param reach: the zeroed marks, the forward layer j in row j and the backward layer j in row n + 1 + j
    :type reach: NDArray
    """
    n = len(domains)
    q_nb = parameters[0]
    s_nb = parameters[1]
    q0 = parameters[2]
    reach[0, q0] = True
    lists[0, 0] = q0
    nb = 1
    cur = 0
    for j in range(fwd_end):
        lo = max(1, domains[j, DOMAIN_MIN])
        hi = min(s_nb, domains[j, DOMAIN_MAX])
        nxt = 1 - cur
        nxt_nb = 0
        for k in range(nb):
            q = lists[cur, k]
            for v in range(lo, hi + 1):
                nq = regular_transition(parameters, s_nb, q, v)
                if nq != 0 and not reach[j + 1, nq]:
                    reach[j + 1, nq] = True
                    lists[nxt, nxt_nb] = nq
                    nxt_nb += 1
        cur = nxt
        nb = nxt_nb
    acc_off = 3 + q_nb * s_nb
    bwd = n + 1
    nb = 0
    cur = 0
    for q in range(1, q_nb + 1):
        if parameters[acc_off + q - 1]:
            reach[bwd + n, q] = True
            lists[cur, nb] = q
            nb += 1
    for j in range(n - 1, bwd_start - 1, -1):
        lo = domains[j, DOMAIN_MIN]
        hi = domains[j, DOMAIN_MAX]
        nxt = 1 - cur
        nxt_nb = 0
        for k in range(nb):
            t = lists[cur, k]
            for e in range(pred_start[t], pred_start[t + 1]):
                p = pred[0, e]
                v = pred[1, e]
                if lo <= v <= hi and not reach[bwd + j, p]:
                    reach[bwd + j, p] = True
                    lists[nxt, nxt_nb] = p
                    nxt_nb += 1
        cur = nxt
        nb = nxt_nb


@njit(cache=True, inline="always")
def write_regular_cuts(domains: NDArray, j: int, cut_lo: int, cut_hi: int, s_nb: int, row: int, out: NDArray) -> int:
    """
    Writes the literals that cut the symbols up to cut_lo and from cut_hi at the layer j.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param j: the layer, which is also the variable
    :type j: int
    :param cut_lo: the largest symbol that [x_j >= cut_lo + 1] must cut, 0 for none
    :type cut_lo: int
    :param cut_hi: the smallest symbol that [x_j <= cut_hi - 1] must cut, s_nb + 1 for none
    :type cut_hi: int
    :param s_nb: the number of symbols
    :type s_nb: int
    :param row: the next row of out
    :type row: int
    :param out: the explanation
    :type out: NDArray

    :return: the next row, -1 when a symbol to cut is inside the bounds of x_j
    :rtype: int
    """
    if cut_lo > 0:
        if cut_lo >= domains[j, DOMAIN_MIN]:
            return -1
        row = write_literal(out, row, j, DOMAIN_MIN, cut_lo + 1)
    if cut_hi <= s_nb:
        if cut_hi <= domains[j, DOMAIN_MAX]:
            return -1
        row = write_literal(out, row, j, DOMAIN_MAX, cut_hi - 1)
    return row


@njit(cache=True, inline="always")
def is_regular_far(dist: NDArray, q: int, j: int, n: int) -> bool:
    """
    Returns whether a state is on no accepted word at the layer j, whatever the bounds are.

    :param dist: the distances of regular_distances
    :type dist: NDArray
    :param q: the state
    :type q: int
    :param j: the layer
    :type j: int
    :param n: the number of variables
    :type n: int

    :return: True when the state is farther than j from the initial state, or farther than n - j from acceptance
    :rtype: bool
    """
    return dist[0, q] > j or dist[1, q] > n - j


@njit(cache=True, inline="always")
def write_regular_cuts_before(
    domains: NDArray,
    parameters: NDArray,
    i: int,
    reach: NDArray,
    dist: NDArray,
    pred_start: NDArray,
    pred: NDArray,
    dead: NDArray,
    dead_lists: NDArray,
    dead_nb: int,
    row: int,
    out: NDArray,
) -> int:
    """
    Writes the literals of the layers before i that keep the dead states of the layer i unreachable.

    At each layer j, an edge into a dead state from a reachable state must be cut by a literal on x_j: its symbol is
    out of the bounds of x_j, else the dead state would be reachable. Each other edge into a dead state comes from an
    unreachable state, which becomes dead at the layer j, unless the literal cuts the edge already, or unless it is
    on no accepted word at the layer j (is_regular_far). The initial state is reachable, thus no dead state is left at
    the layer 0. Each layer walks only the edges into the dead states.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the DFA description
    :type parameters: NDArray
    :param i: the layer of the dead states
    :type i: int
    :param reach: the marks of mark_regular_reachable
    :type reach: NDArray
    :param dist: the distances of regular_distances
    :type dist: NDArray
    :param pred_start: the start of the transitions into each state, from regular_predecessors
    :type pred_start: NDArray
    :param pred: the transitions grouped by their next state, from regular_predecessors
    :type pred: NDArray
    :param dead: two rows of Q + 1 marks, the first with the dead states of the layer i, the second clear
    :type dead: NDArray
    :param dead_lists: two rows of Q + 1 cells, the first with the dead states of the layer i
    :type dead_lists: NDArray
    :param dead_nb: the number of dead states of the layer i
    :type dead_nb: int
    :param row: the next row of out
    :type row: int
    :param out: the explanation
    :type out: NDArray

    :return: the next row, -1 when a symbol to cut is inside the bounds of its variable
    :rtype: int
    """
    n = len(domains)
    s_nb = parameters[1]
    cur = 0
    nb = dead_nb
    for j in range(i - 1, -1, -1):
        if nb == 0:
            break
        lo = domains[j, DOMAIN_MIN]
        hi = domains[j, DOMAIN_MAX]
        cut_lo = 0
        cut_hi = s_nb + 1
        if lo > 1 or hi < s_nb:  # else no edge from a reachable state goes into a dead state
            for k in range(nb):
                t = dead_lists[cur, k]
                for e in range(pred_start[t], pred_start[t + 1]):
                    if reach[j, pred[0, e]]:
                        v = pred[1, e]
                        if v < lo:
                            cut_lo = max(cut_lo, v)
                        else:
                            cut_hi = min(cut_hi, v)
        row = write_regular_cuts(domains, j, cut_lo, cut_hi, s_nb, row, out)
        if row < 0:
            return row
        nxt = 1 - cur
        nxt_nb = 0
        for k in range(nb):
            t = dead_lists[cur, k]
            dead[cur, t] = False
            for e in range(pred_start[t], pred_start[t + 1]):
                v = pred[1, e]
                p = pred[0, e]
                if cut_lo < v < cut_hi and not reach[j, p] and not dead[nxt, p] and not is_regular_far(dist, p, j, n):
                    dead[nxt, p] = True
                    dead_lists[nxt, nxt_nb] = p
                    nxt_nb += 1
        cur = nxt
        nb = nxt_nb
    return row


@njit(cache=True, inline="always")
def write_regular_cuts_after(
    domains: NDArray,
    parameters: NDArray,
    i: int,
    reach: NDArray,
    dist: NDArray,
    dead: NDArray,
    dead_lists: NDArray,
    dead_nb: int,
    row: int,
    out: NDArray,
) -> int:
    """
    Writes the literals of the layers from i that keep the dead states of the layer i from an accepting state at the
    layer n.

    At each layer j, an edge from a dead state into a state that reaches acceptance must be cut by a literal on x_j:
    its symbol is out of the bounds of x_j, else the dead state would reach acceptance. Each other edge from a dead
    state goes into a state that does not reach acceptance, which becomes dead at the layer j + 1, unless the literal
    cuts the edge already, or unless it is on no accepted word at the layer j + 1 (is_regular_far). The dead states of
    the layer n are not accepting. Each layer walks only the edges from the dead states.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the DFA description
    :type parameters: NDArray
    :param i: the layer of the dead states
    :type i: int
    :param reach: the marks of mark_regular_reachable
    :type reach: NDArray
    :param dist: the distances of regular_distances
    :type dist: NDArray
    :param dead: two rows of Q + 1 marks, the first with the dead states of the layer i, the second clear
    :type dead: NDArray
    :param dead_lists: two rows of Q + 1 cells, the first with the dead states of the layer i
    :type dead_lists: NDArray
    :param dead_nb: the number of dead states of the layer i
    :type dead_nb: int
    :param row: the next row of out
    :type row: int
    :param out: the explanation
    :type out: NDArray

    :return: the next row, -1 when a symbol to cut is inside the bounds of its variable
    :rtype: int
    """
    n = len(domains)
    s_nb = parameters[1]
    bwd = n + 1
    cur = 0
    nb = dead_nb
    for j in range(i, n):
        if nb == 0:
            break
        lo = domains[j, DOMAIN_MIN]
        hi = domains[j, DOMAIN_MAX]
        cut_lo = 0
        cut_hi = s_nb + 1
        if lo > 1 or hi < s_nb:  # else no edge from a dead state goes into a state that reaches acceptance
            for k in range(nb):
                p = dead_lists[cur, k]
                for v in range(1, s_nb + 1):
                    nq = regular_transition(parameters, s_nb, p, v)
                    if nq != 0 and reach[bwd + j + 1, nq]:
                        if v < lo:
                            cut_lo = max(cut_lo, v)
                        else:
                            cut_hi = min(cut_hi, v)
        row = write_regular_cuts(domains, j, cut_lo, cut_hi, s_nb, row, out)
        if row < 0:
            return row
        nxt = 1 - cur
        nxt_nb = 0
        for k in range(nb):
            p = dead_lists[cur, k]
            dead[cur, p] = False
            for v in range(cut_lo + 1, cut_hi):
                nq = regular_transition(parameters, s_nb, p, v)
                if nq != 0 and not dead[nxt, nq] and not is_regular_far(dist, nq, j + 1, n):
                    dead[nxt, nq] = True
                    dead_lists[nxt, nxt_nb] = nq
                    nxt_nb += 1
        cur = nxt
        nb = nxt_nb
    return row


@njit(cache=True)
def explain_regular(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of the regular constraint by the edges of the layered graph that the bounds cut
    ([gange-mdd] in design/proposals/lcg.md, 5.3):

    - [x_i >= v]: each edge of the layer i with a symbol below v leaves a state that the initial state does not
      reach, or goes into a state that does not reach acceptance. The explanation keeps these states dead, layer by
      layer away from i, and writes a bound of x_j only at a layer j where an edge from a dead state reaches a live
      one, as weak as it can be; the bound of x_i itself only for the symbols below its own bound that no dead state
      cuts. A state that is dead from both sides is kept dead after the layer i. A state on no accepted word at its
      layer, whatever the bounds are, needs no literal (is_regular_far);
    - [x_i <= v]: the same, for the symbols above v;
    - a failure: the initial state does not reach acceptance; the same rule keeps it dead from the layer 0.

    The explanation allocates its marks, (2 * n + 6) * (Q + 1) bytes, and its lists, O(Q * S) cells: the signature of
    the explain functions gives no state, and out has only 6 * n cells. The cost is O(Q * S) for the distances and the
    predecessors, then the marks and the sweeps walk only the edges of the states in their lists. The distances and
    the predecessors depend only on the automaton, but without a state each call computes them again.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the DFA description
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
    if n == 0:
        return 0
    q_nb = parameters[0]
    s_nb = parameters[1]
    qr = q_nb + 1
    qs = q_nb * s_nb
    reach = np.zeros((2 * n + 6, qr), dtype=np.bool_)
    dead = reach[2 * n + 2 : 2 * n + 4]
    dead_after = reach[2 * n + 4 :]
    cells = np.empty(8 * qr + 1 + 2 * qs, dtype=np.int32)
    dist = cells[: 2 * qr].reshape((2, qr))
    lists = cells[2 * qr : 6 * qr].reshape((4, qr))
    pred_start = cells[6 * qr : 7 * qr + 1]
    pred_fill = cells[7 * qr + 1 : 8 * qr + 1]
    pred = cells[8 * qr + 1 :].reshape((2, qs))
    regular_predecessors(parameters, pred_start, pred_fill, pred)
    regular_distances(parameters, pred_start, pred, pred_fill, dist)
    if var_idx < 0:
        q0 = parameters[2]
        if dist[1, q0] > n:
            return 0  # no word of length n is accepted
        mark_regular_reachable(domains, parameters, 0, 0, pred_start, pred, lists, reach)
        if reach[n + 1, q0]:
            return explain_naive(domains, parameters, var_idx, side, value, out)
        dead_after[0, q0] = True
        lists[2, 0] = q0
        row = write_regular_cuts_after(domains, parameters, 0, reach, dist, dead_after, lists[2:], 1, 0, out)
        return row if row >= 0 else explain_naive(domains, parameters, var_idx, side, value, out)
    i = var_idx
    mark_regular_reachable(domains, parameters, i, i + 1, pred_start, pred, lists, reach)
    if side == DOMAIN_MIN:
        v_lo = 1
        v_hi = min(s_nb, value - 1)
    else:
        v_lo = max(1, value + 1)
        v_hi = s_nb
    bwd_next = n + 1 + i + 1
    # the symbols that no dead state cuts: the bound of x_i must cut them
    cut_lo = 0
    cut_hi = s_nb + 1
    for q in range(1, q_nb + 1):
        if reach[i, q]:
            for v in range(v_lo, v_hi + 1):
                nq = regular_transition(parameters, s_nb, q, v)
                if nq != 0 and reach[bwd_next, nq]:
                    if side == DOMAIN_MIN:
                        cut_lo = max(cut_lo, v)
                    else:
                        cut_hi = min(cut_hi, v)
    row = write_regular_cuts(domains, i, cut_lo, cut_hi, s_nb, 0, out)
    if row < 0:
        return explain_naive(domains, parameters, var_idx, side, value, out)
    if side == DOMAIN_MIN:
        v_lo = max(v_lo, cut_lo + 1)
    else:
        v_hi = min(v_hi, cut_hi - 1)
    # the states to keep unreachable at the layer i, and the states to keep dead at the layer i + 1
    before_nb = 0
    after_nb = 0
    for q in range(1, q_nb + 1):
        for v in range(v_lo, v_hi + 1):
            nq = regular_transition(parameters, s_nb, q, v)
            if nq != 0:
                if not reach[bwd_next, nq]:
                    if not dead_after[0, nq] and not is_regular_far(dist, nq, i + 1, n):
                        dead_after[0, nq] = True
                        lists[2, after_nb] = nq
                        after_nb += 1
                elif not dead[0, q] and not is_regular_far(dist, q, i, n):
                    dead[0, q] = True
                    lists[0, before_nb] = q
                    before_nb += 1
    row = write_regular_cuts_before(
        domains, parameters, i, reach, dist, pred_start, pred, dead, lists[:2], before_nb, row, out
    )
    if row < 0:
        return explain_naive(domains, parameters, var_idx, side, value, out)
    row = write_regular_cuts_after(domains, parameters, i + 1, reach, dist, dead_after, lists[2:], after_nb, row, out)
    return row if row >= 0 else explain_naive(domains, parameters, var_idx, side, value, out)
