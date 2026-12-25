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
import itertools
import random
from collections.abc import Callable

import numpy as np

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_FLAG_IDEMPOTENT,
    PROP_FLAG_LOCAL_GUARDS,
    PROP_FLAG_REPORTS_CHANGES,
    PROP_INCONSISTENCY,
)
from nucs.numba_helper import NUMBA_DISABLE_JIT
from nucs.propagators.explanations import EXPLAIN_SIDE, EXPLAIN_VALUE, EXPLAIN_VAR_IDX, explain_naive
from nucs.propagators.guards import GUARD_BIAS
from nucs.propagators.propagators import ALGORITHM_FLAGS, COMPUTE_DOMAINS_FCTS, EXPLAIN_FCTS, get_state_sz


class PropagatorTest:
    def assert_compute_domains(
        self,
        compute_domains_fct: Callable,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        domains_arr = np.array(
            [(domain, domain) if isinstance(domain, int) else domain for domain in domains], dtype=np.int32
        )
        parameters_arr = np.array(parameters, dtype=np.int32)
        # a zero state block, of the size that the propagator declares; empty when it declares none
        trailed_nb, hint_nb = _get_state_sz(compute_domains_fct, domains_arr, parameters)
        prop_state_arr = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
        report_idx = trailed_nb if _get_flags(compute_domains_fct) & PROP_FLAG_REPORTS_CHANGES else -1
        status = self._call(compute_domains_fct, domains_arr, parameters_arr, prop_state_arr, report_idx)
        # The engine calls a non-idempotent propagator again after each change, so only the fixpoint is observable: do
        # not assert one call.
        if not _get_flags(compute_domains_fct) & PROP_FLAG_IDEMPOTENT:
            while status == PROP_CONSISTENCY:
                previous = domains_arr.copy()
                status = self._call(compute_domains_fct, domains_arr, parameters_arr, prop_state_arr, report_idx)
                if np.array_equal(previous, domains_arr):
                    break
        assert status == consistency_result
        if expected_domains:
            assert np.all(domains_arr == np.array(expected_domains))

    @staticmethod
    def _call(
        compute_domains_fct: Callable,
        domains_arr: np.ndarray,
        parameters_arr: np.ndarray,
        prop_state_arr: np.ndarray,
        report_idx: int,
    ) -> int:
        """
        Calls a propagator as bc_algorithm does, and checks what it reports.

        With PROP_FLAG_REPORTS_CHANGES, a 0 in the report cell lets the engine skip update_domains. The engine cannot
        check the report, so a false 0 silently loses a pruning, or gives a wrong answer. This checks the report at each
        call.

        Only a false 0 is an error: a false 1 only costs the scan.
        """
        if report_idx >= 0:
            prop_state_arr[report_idx] = 1  # what the engine writes before every call
        before = domains_arr.copy()
        status = compute_domains_fct(domains_arr, parameters_arr, prop_state_arr)
        if report_idx >= 0 and status == PROP_CONSISTENCY and prop_state_arr[report_idx] == 0:
            assert np.array_equal(before, domains_arr), (
                f"{compute_domains_fct.__name__} reported no change but narrowed a domain: "
                f"{before.tolist()} -> {domains_arr.tolist()}"
            )
        return status

    def assert_guards_are_sound(
        self, compute_domains_fct: Callable, root: list[tuple[int, int]], parameters: list[int]
    ) -> None:
        """
        Checks the guards of a propagator by brute force (see nucs.propagators.guards): after a call, a change that the
        guards accept must not make another call useful.

        Local guards are valid only below the node of the call. The check does what the engine does with the cell that
        tells it: no guard accepts a change after a backtrack.

        For each box of the root and each box below it, it calls the propagator on the first box, then on the second one
        with the same state block, as the engine does in a node and in one of its children. The guards must be correct in
        the child, and in the parent after a backtrack, because they are not trailed. In the two nodes, it takes each box
        that the guards accept, and calls the propagator with a new state block: the call must narrow nothing. A call
        that narrows the box and stays active counts too: the engine does not call an idempotent propagator again.

        :param compute_domains_fct: the compute_domains function under test
        :type compute_domains_fct: Callable
        :param root: the box, small enough to look at all its pairs of nested boxes
        :type root: list[tuple[int, int]]
        :param parameters: the propagator parameters
        :type parameters: list[int]
        """
        n = len(root)
        parameters_arr = np.array(parameters, dtype=np.int32)
        trailed_nb, hint_nb = _get_state_sz(compute_domains_fct, np.array(root), parameters)
        state_sz = trailed_nb + hint_nb
        local_guards = bool(_get_flags(compute_domains_fct) & PROP_FLAG_LOCAL_GUARDS)
        useful: dict[tuple[tuple[int, int], ...], bool] = {}

        def call(box: tuple[tuple[int, int], ...], state: np.ndarray) -> tuple[tuple[int, int], ...] | None:
            """Calls the propagator, and returns the box that it leaves, or None when the engine makes no other call."""
            domains = np.array(box, dtype=np.int32)
            if local_guards:
                state[trailed_nb - 1] = 0
            status = compute_domains_fct(domains, parameters_arr, state)
            if local_guards:
                assert state[trailed_nb - 1] == (status == PROP_CONSISTENCY), f"{box}: are the guards valid?"
            return tuple((int(lo), int(hi)) for lo, hi in domains) if status == PROP_CONSISTENCY else None

        def is_useful(box: tuple[tuple[int, int], ...]) -> bool:
            if box not in useful:
                domains = np.array(box, dtype=np.int32)
                status = compute_domains_fct(domains, parameters_arr, np.zeros(state_sz, dtype=np.int32))
                useful[box] = status == PROP_INCONSISTENCY or not np.array_equal(domains, np.array(box))
            return useful[box]

        def check(node: tuple[tuple[int, int], ...], state: np.ndarray, label: str) -> None:
            choices = []
            for idx, (lo, hi) in enumerate(node):
                below = int(state[state_sz - 2 * (n - idx)]) ^ GUARD_BIAS
                above = int(state[state_sz - 2 * (n - idx) + 1])
                choices.append(
                    [(lo, hi)]
                    + [(a, b) for a, b in _sub_intervals(lo, hi) if a < below and b > above and (a, b) != (lo, hi)]
                )
            for box in itertools.product(*choices):
                assert not is_useful(box), f"{label}: the guards accept {box}, but a call is useful"

        for start in itertools.product(*(_sub_intervals(lo, hi) for lo, hi in root)):
            parent_state = np.zeros(state_sz, dtype=np.int32)
            parent = call(start, parent_state)
            if parent is None:
                continue
            check(parent, parent_state, f"after a call on {start}")
            for child in itertools.product(*(_sub_intervals(lo, hi) for lo, hi in parent)):
                state = parent_state.copy()
                node = call(child, state)
                if node is not None:
                    check(node, state, f"after calls on {parent} and {child}")
                if not local_guards:
                    check(parent, state, f"after calls on {parent} and {child}, and a backtrack")

    def assert_live_set_is_sound(
        self,
        compute_domains_fct: Callable,
        domains: np.ndarray,
        parameters: list[int],
        rng: np.random.Generator,
        backtrack: bool,
        label: str = "",
    ) -> None:
        """
        Checks a propagator that keeps a live set, or another trailed state, against the same propagator with a new state
        block. It does not see a rule that is wrong in the two: the tests with a new block must check the rules.

        The state block is sound only because domains narrow in a branch, so the check follows a chain of small
        narrowings, one block for the chain, and compares status, bounds and change report at each step.

        With backtrack, the chain also restores the trailed prefix and the bounds, and descends differently, as at a
        choice point. Only the prefix is restored: the permutation stays as the abandoned subtree left it, which is
        sound only because a leaving element is parked past the live prefix.

        :param compute_domains_fct: the compute_domains function under test
        :type compute_domains_fct: Callable
        :param domains: the starting domains, narrowed in place
        :type domains: np.ndarray
        :param parameters: the propagator parameters
        :type parameters: list[int]
        :param rng: the source of the narrowings
        :type rng: np.random.Generator
        :param backtrack: whether the chain restores a choice point partway through
        :type backtrack: bool
        :param label: what names the chain in a failure, typically its seed, so that it can be replayed
        :type label: str
        """
        trailed_nb, hint_nb = _get_state_sz(compute_domains_fct, domains, parameters)
        report_idx = trailed_nb if _get_flags(compute_domains_fct) & PROP_FLAG_REPORTS_CHANGES else -1
        parameters_arr = np.array(parameters, dtype=np.int32)
        warm_state = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
        n = len(domains)

        def narrow(doms: np.ndarray) -> None:
            # only narrow: the engine never widens in a branch, and the live sets need this
            i = int(rng.integers(0, n))
            if doms[i, DOMAIN_MIN] < doms[i, DOMAIN_MAX]:
                if rng.integers(0, 2):
                    doms[i, DOMAIN_MIN] += 1
                else:
                    doms[i, DOMAIN_MAX] -= 1

        def step(doms: np.ndarray) -> int:
            cold_domains = doms.copy()
            cold_state = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
            if report_idx >= 0:
                warm_state[report_idx] = cold_state[report_idx] = 1  # what the engine pre-sets
            warm_status = compute_domains_fct(doms, parameters_arr, warm_state)
            cold_status = compute_domains_fct(cold_domains, parameters_arr, cold_state)
            assert warm_status == cold_status, (
                f"{label}: status {warm_status} with a used block, {cold_status} with a new one"
            )
            assert np.array_equal(doms, cold_domains), (
                f"{label}: {doms.tolist()} with a used block, {cold_domains.tolist()} with a new one"
            )
            if report_idx >= 0:
                assert warm_state[report_idx] == cold_state[report_idx], f"{label}: the change reports differ"
            return warm_status

        node_domains = domains.copy()
        for _ in range(3):
            narrow(node_domains)
            if step(node_domains) != PROP_CONSISTENCY:
                return
        if not backtrack:
            for _ in range(9):
                narrow(node_domains)
                if step(node_domains) != PROP_CONSISTENCY:
                    return
            return
        trailed_mark = warm_state[:trailed_nb].copy()  # the choice point: the undo trail holds this and the bounds
        domains_mark = node_domains.copy()
        for _ in range(6):  # descend, permuting the live array as it goes
            narrow(node_domains)
            if step(node_domains) != PROP_CONSISTENCY:
                break
        warm_state[:trailed_nb] = trailed_mark  # backtrack: exactly what the undo trail undoes, and no more
        node_domains = domains_mark.copy()
        for _ in range(6):  # and away down a different branch
            narrow(node_domains)
            if step(node_domains) != PROP_CONSISTENCY:
                return

    def assert_sound_against_brute_force(
        self,
        compute_domains_fct: Callable,
        bounds: list[tuple[int, int]],
        parameters: list[int],
        is_solution: Callable[[tuple[int, ...]], bool],
        assumption: Callable[[tuple[int, ...]], bool] | None = None,
    ) -> None:
        """
        Checks one call of a propagator, from a new state block, against an enumeration of the box.

        The propagator must never prune a solution value, never fail while a solution exists, never leave an empty
        domain without failing, and claim entailment only when all the points left are solutions. An idempotent
        propagator must narrow nothing on a second call; another is run to its fixpoint. The change report is checked at
        each call.

        The explanations are also checked at each call (see _assert_explanations), and again on a sub-box, where an
        explanation that is too short lets in a solution.

        A propagator that needs another constraint (element_l_eq_alldifferent with an alldifferent) is checked on the
        conjunction: only the points that satisfy the assumption count.

        :param compute_domains_fct: the compute_domains function under test
        :type compute_domains_fct: Callable
        :param bounds: the domains, small enough to enumerate
        :type bounds: list[tuple[int, int]]
        :param parameters: the propagator parameters
        :type parameters: list[int]
        :param is_solution: whether a point of the box satisfies the constraint
        :type is_solution: Callable[[tuple[int, ...]], bool]
        :param assumption: whether a point satisfies the constraints the propagator relies on, None for none
        :type assumption: Callable[[tuple[int, ...]], bool] | None
        """
        points = [
            point
            for point in itertools.product(*[range(lo, hi + 1) for lo, hi in bounds])
            if assumption is None or assumption(point)
        ]
        if not points:
            return
        solutions = [point for point in points if is_solution(point)]
        domains = np.array(bounds, dtype=np.int32)
        parameters_arr = np.array(parameters, dtype=np.int32)
        trailed_nb, hint_nb = _get_state_sz(compute_domains_fct, domains, parameters)
        state = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
        report_idx = trailed_nb if _get_flags(compute_domains_fct) & PROP_FLAG_REPORTS_CHANGES else -1
        status = self._call(compute_domains_fct, domains, parameters_arr, state, report_idx)
        explain_fct = _get_explain_fct(compute_domains_fct)
        box = np.array(bounds, dtype=np.int32)
        _assert_explanations(explain_fct, parameters_arr, box, box, domains, status, solutions)
        idempotent = _get_flags(compute_domains_fct) & PROP_FLAG_IDEMPOTENT
        if not idempotent:
            while status == PROP_CONSISTENCY:
                previous = domains.copy()
                status = self._call(compute_domains_fct, domains, parameters_arr, state, report_idx)
                _assert_explanations(explain_fct, parameters_arr, box, previous, domains, status, solutions)
                if np.array_equal(previous, domains):
                    break
        self._assert_explanations_on_a_sub_box(compute_domains_fct, bounds, parameters_arr, solutions)
        if status == PROP_INCONSISTENCY:
            assert not solutions, f"declared inconsistent but {solutions[0]} is a solution: {bounds} {parameters}"
            return
        # a propagator only narrows: a widening gives back values that another propagator removed
        assert np.all(domains[:, DOMAIN_MIN] >= box[:, DOMAIN_MIN]) and np.all(
            domains[:, DOMAIN_MAX] <= box[:, DOMAIN_MAX]
        ), f"widened a domain: {bounds} {parameters} -> {domains.tolist()}"
        assert np.all(domains[:, DOMAIN_MIN] <= domains[:, DOMAIN_MAX]), (
            f"left a domain empty without failing: {bounds} {parameters} -> {domains.tolist()}"
        )
        for solution in solutions:
            for i, value in enumerate(solution):
                assert domains[i, DOMAIN_MIN] <= value <= domains[i, DOMAIN_MAX], (
                    f"pruned x[{i}]={value} of {solution}: {bounds} {parameters} -> {domains.tolist()}"
                )
        if status == PROP_ENTAILMENT:
            for point in itertools.product(*[range(lo, hi + 1) for lo, hi in domains.tolist()]):
                assert (assumption is not None and not assumption(point)) or is_solution(point), (
                    f"declared entailed but {point} is not a solution: {bounds} {parameters}"
                )
        elif idempotent:
            fixpoint = domains.copy()
            status = self._call(compute_domains_fct, domains, parameters_arr, state, report_idx)
            assert status != PROP_INCONSISTENCY and np.array_equal(domains, fixpoint), (
                f"not idempotent: {bounds} {parameters} -> {fixpoint.tolist()} -> {domains.tolist()}"
            )

    def assert_bounds_consistent_against_brute_force(
        self,
        compute_domains_fct: Callable,
        bounds: list[tuple[int, int]],
        parameters: list[int],
        is_solution: Callable[[tuple[int, ...]], bool],
    ) -> None:
        """
        Checks one call of a propagator, from a new state block, for bounds consistency: it fails only when the box has
        no solution, and each bound left is the value of a solution. Only for a propagator that is bounds consistent.

        :param compute_domains_fct: the compute_domains function under test
        :type compute_domains_fct: Callable
        :param bounds: the domains, small enough to enumerate
        :type bounds: list[tuple[int, int]]
        :param parameters: the propagator parameters
        :type parameters: list[int]
        :param is_solution: whether a point of the box satisfies the constraint
        :type is_solution: Callable[[tuple[int, ...]], bool]
        """
        solutions = [
            point for point in itertools.product(*[range(lo, hi + 1) for lo, hi in bounds]) if is_solution(point)
        ]
        domains = np.array(bounds, dtype=np.int32)
        trailed_nb, hint_nb = _get_state_sz(compute_domains_fct, domains, parameters)
        state = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
        report_idx = trailed_nb if _get_flags(compute_domains_fct) & PROP_FLAG_REPORTS_CHANGES else -1
        status = self._call(compute_domains_fct, domains, np.array(parameters, dtype=np.int32), state, report_idx)
        if not solutions:
            assert status == PROP_INCONSISTENCY, f"no solution but no failure: {bounds} {parameters}"
            return
        assert status != PROP_INCONSISTENCY, f"declared inconsistent with a solution: {bounds} {parameters}"
        for i in range(len(bounds)):
            values = [solution[i] for solution in solutions]
            assert domains[i].tolist() == [min(values), max(values)], (
                f"x[{i}] is not bounds consistent: {bounds} {parameters} -> {domains.tolist()}"
            )

    def _assert_explanations_on_a_sub_box(
        self,
        compute_domains_fct: Callable,
        bounds: list[tuple[int, int]],
        parameters: np.ndarray,
        solutions: list[tuple[int, ...]],
    ) -> None:
        """
        Calls a propagator on a sub-box of the box of a brute-force test, to its fixpoint when not idempotent, and
        checks the explanations against the solutions of the box.

        The sub-box takes one value off each domain with two values or more: the min for an even index, the max for an
        odd index.

        :param compute_domains_fct: the compute_domains function under test
        :type compute_domains_fct: Callable
        :param bounds: the box of the test, the root bounds of the explanations
        :type bounds: list[tuple[int, int]]
        :param parameters: the propagator parameters
        :type parameters: np.ndarray
        :param solutions: the solutions inside the box of the test
        :type solutions: list[tuple[int, ...]]
        """
        root = np.array(bounds, dtype=np.int32)
        domains = root.copy()
        for i in range(len(domains)):
            if domains[i, DOMAIN_MIN] < domains[i, DOMAIN_MAX]:
                if i & 1:
                    domains[i, DOMAIN_MAX] -= 1
                else:
                    domains[i, DOMAIN_MIN] += 1
        self._assert_explanations_in_box(compute_domains_fct, root, domains, parameters, solutions)

    def _assert_explanations_in_box(
        self,
        compute_domains_fct: Callable,
        root: np.ndarray,
        domains: np.ndarray,
        parameters: np.ndarray,
        solutions: list[tuple[int, ...]],
    ) -> None:
        """
        Calls a propagator on a box, to its fixpoint when not idempotent, and checks the explanations of each call
        against the solutions of the root box.

        :param compute_domains_fct: the compute_domains function under test
        :type compute_domains_fct: Callable
        :param root: the root box, the root bounds of the explanations
        :type root: np.ndarray
        :param domains: the box of the first call, inside the root box; the calls narrow it
        :type domains: np.ndarray
        :param parameters: the propagator parameters
        :type parameters: np.ndarray
        :param solutions: the solutions inside the root box
        :type solutions: list[tuple[int, ...]]
        """
        trailed_nb, hint_nb = _get_state_sz(compute_domains_fct, domains, parameters.tolist())
        state = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
        report_idx = trailed_nb if _get_flags(compute_domains_fct) & PROP_FLAG_REPORTS_CHANGES else -1
        explain_fct = _get_explain_fct(compute_domains_fct)
        idempotent = _get_flags(compute_domains_fct) & PROP_FLAG_IDEMPOTENT
        while True:
            previous = domains.copy()
            status = self._call(compute_domains_fct, domains, parameters, state, report_idx)
            _assert_explanations(explain_fct, parameters, root, previous, domains, status, solutions)
            if idempotent or status != PROP_CONSISTENCY or np.array_equal(previous, domains):
                return

    def assert_explanations_against_brute_force(
        self,
        compute_domains_fct: Callable,
        root_bounds: list[tuple[int, int]],
        parameters: list[int],
        is_solution: Callable[[tuple[int, ...]], bool],
    ) -> None:
        """
        Calls a propagator on each sub-box of a root box, and checks the explanations against the solutions of the root
        box (design/proposals/lcg.md, 7.2).

        A too-short explanation lets in a solution outside the box of the call. This sees all the sub-boxes, also those
        where a Boolean is 0.

        :param compute_domains_fct: the compute_domains function under test
        :type compute_domains_fct: Callable
        :param root_bounds: the root box, small enough to enumerate its sub-boxes
        :type root_bounds: list[tuple[int, int]]
        :param parameters: the propagator parameters
        :type parameters: list[int]
        :param is_solution: whether a point of the root box satisfies the constraint
        :type is_solution: Callable[[tuple[int, ...]], bool]
        """
        root = np.array(root_bounds, dtype=np.int32)
        parameters_arr = np.array(parameters, dtype=np.int32)
        solutions = [
            point for point in itertools.product(*[range(lo, hi + 1) for lo, hi in root_bounds]) if is_solution(point)
        ]
        intervals = [
            [(lo, hi) for lo in range(root_lo, root_hi + 1) for hi in range(lo, root_hi + 1)]
            for root_lo, root_hi in root_bounds
        ]
        for sub_box in itertools.product(*intervals):
            domains = np.array(sub_box, dtype=np.int32)
            self._assert_explanations_in_box(compute_domains_fct, root, domains, parameters_arr, solutions)

    @staticmethod
    def assert_explain(
        compute_domains_fct: Callable,
        domains: list[tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        """
        Checks the explanation of a literal or a failure against the rows of a rule.

        The brute-force checks find an explanation that is too short; this finds one that is too long, such as the naive
        one.

        :param compute_domains_fct: the compute_domains function of the propagator
        :type compute_domains_fct: Callable
        :param domains: the bounds that the call read
        :type domains: list[tuple[int, int]]
        :param parameters: the propagator parameters
        :type parameters: list[int]
        :param literal: the literal to explain, as (var_idx, side, value), with var_idx -1 for a failure
        :type literal: tuple[int, int, int]
        :param expected_rows: the expected rows (var_idx, side, value), in any order
        :type expected_rows: list[tuple[int, int, int]]
        """
        domains_arr = np.array(domains, dtype=np.int32)
        out = np.zeros((2 * len(domains), 3), dtype=np.int32)
        var_idx, side, value = literal
        row_nb = _get_explain_fct(compute_domains_fct)(
            domains_arr, np.array(parameters, dtype=np.int32), var_idx, side, value, out
        )
        rows = out[:row_nb, [EXPLAIN_VAR_IDX, EXPLAIN_SIDE, EXPLAIN_VALUE]].tolist()
        assert sorted(map(tuple, rows)) == sorted(expected_rows), f"{literal} in {domains}: {rows}"


def _sub_intervals(lo: int, hi: int) -> list[tuple[int, int]]:
    """
    Returns all the intervals within [lo, hi].
    """
    return [(a, b) for a in range(lo, hi + 1) for b in range(a, hi + 1)]


def random_bounds(rng: random.Random, k: int, lo: int, hi: int) -> list[tuple[int, int]]:
    """
    Returns k random intervals within [lo, hi], for brute-force tests.

    :param rng: the source of the intervals
    :type rng: random.Random
    :param k: the number of intervals
    :type k: int
    :param lo: the smallest value
    :type lo: int
    :param hi: the largest value
    :type hi: int

    :return: the intervals
    :rtype: list[tuple[int, int]]
    """
    bounds = []
    for _ in range(k):
        a = rng.randint(lo, hi)
        bounds.append((a, rng.randint(a, hi)))
    return bounds


def _assert_explanations(
    explain_fct: Callable,
    parameters: np.ndarray,
    root: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    status: int,
    solutions: list[tuple[int, ...]],
) -> None:
    """
    Checks the explanations of one propagator call against an enumeration of the box: the brute-force test of
    design/proposals/lcg.md, 7.2.

    For each literal that the call set, and the weakest literal on the same bound, the explanation must hold in the box
    that the call read, and each solution in the root box cut by the explanation must satisfy the literal. For a
    failure, no solution can be in that box.

    :param explain_fct: the explain function of the propagator
    :type explain_fct: Callable
    :param parameters: the propagator parameters
    :type parameters: np.ndarray
    :param root: the box of the brute-force test, the root bounds
    :type root: np.ndarray
    :param before: the bounds that the call read
    :type before: np.ndarray
    :param after: the bounds that the call wrote
    :type after: np.ndarray
    :param status: what the call returned
    :type status: int
    :param solutions: the solutions inside the root box
    :type solutions: list[tuple[int, ...]]
    """
    out = np.zeros((2 * len(before), 3), dtype=np.int32)
    literals: list[tuple[int, int, int]] = []
    if status == PROP_INCONSISTENCY:
        literals.append((-1, DOMAIN_MIN, 0))
    else:
        for i in range(len(before)):
            if after[i, DOMAIN_MIN] > before[i, DOMAIN_MIN]:
                literals.append((i, DOMAIN_MIN, int(after[i, DOMAIN_MIN])))
                literals.append((i, DOMAIN_MIN, int(before[i, DOMAIN_MIN]) + 1))
            if after[i, DOMAIN_MAX] < before[i, DOMAIN_MAX]:
                literals.append((i, DOMAIN_MAX, int(after[i, DOMAIN_MAX])))
                literals.append((i, DOMAIN_MAX, int(before[i, DOMAIN_MAX]) - 1))
    for var_idx, side, value in literals:
        # without the JIT, the engine reads the value from an int32 array, and the sum of two int32 can overflow; with the
        # JIT, another type of argument is only one more compilation
        engine_value = np.int32(value) if NUMBA_DISABLE_JIT else value
        row_nb = explain_fct(before.copy(), parameters, var_idx, side, engine_value, out)
        box = root.copy()
        for idx, lit_side, lit_value in out[:row_nb, [EXPLAIN_VAR_IDX, EXPLAIN_SIDE, EXPLAIN_VALUE]].tolist():
            if lit_side == DOMAIN_MIN:
                assert before[idx, DOMAIN_MIN] >= lit_value, f"[x{idx} >= {lit_value}] is not true in {before.tolist()}"
                box[idx, DOMAIN_MIN] = max(box[idx, DOMAIN_MIN], lit_value)
            else:
                assert before[idx, DOMAIN_MAX] <= lit_value, f"[x{idx} <= {lit_value}] is not true in {before.tolist()}"
                box[idx, DOMAIN_MAX] = min(box[idx, DOMAIN_MAX], lit_value)
        for solution in solutions:
            if all(box[i, DOMAIN_MIN] <= v <= box[i, DOMAIN_MAX] for i, v in enumerate(solution)):
                assert var_idx >= 0, f"the explanation {box.tolist()} of a failure holds the solution {solution}"
                assert (solution[var_idx] >= value) if side == DOMAIN_MIN else (solution[var_idx] <= value), (
                    f"the explanation {box.tolist()} of [x{var_idx} {'>=' if side == DOMAIN_MIN else '<='} {value}] "
                    f"holds the solution {solution}"
                )


def _get_explain_fct(compute_domains_fct: Callable) -> Callable:
    """
    Returns the explain function of the propagator of a compute_domains function, by identity, as _is_idempotent; an
    unknown function gets explain_naive.
    """
    for algorithm, fct in enumerate(COMPUTE_DOMAINS_FCTS):
        if fct is compute_domains_fct:
            return EXPLAIN_FCTS[algorithm]
    return explain_naive


def _get_flags(compute_domains_fct: Callable) -> int:
    """
    Returns the PROP_FLAG_* of the propagator of a compute_domains function, by identity; an unknown function is
    idempotent and has no other property.
    """
    for algorithm, fct in enumerate(COMPUTE_DOMAINS_FCTS):
        if fct is compute_domains_fct:
            return ALGORITHM_FLAGS[algorithm]
    return PROP_FLAG_IDEMPOTENT


def _get_state_sz(compute_domains_fct: Callable, domains_arr: np.ndarray, parameters: list[int]) -> tuple[int, int]:
    """
    Returns the (trailed_nb, hint_nb) size of the state block of a compute_domains function, by identity, as
    _get_flags; an unknown function has none.
    """
    for algorithm, fct in enumerate(COMPUTE_DOMAINS_FCTS):
        if fct is compute_domains_fct:
            return get_state_sz(algorithm, len(domains_arr), parameters)
    return 0, 0
