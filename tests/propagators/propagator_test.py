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
    PROP_FLAG_REPORTS_CHANGES,
    PROP_INCONSISTENCY,
)
from nucs.propagators.explanations import EXPLAIN_SIDE, EXPLAIN_VALUE, EXPLAIN_VAR_IDX, explain_naive
from nucs.propagators.propagators import ALGORITHM_FLAGS, COMPUTE_DOMAINS_FCTS, EXPLAIN_FCTS, GET_STATE_FCTS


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
        # a fresh, zeroed state block, correctly sized by the propagator's own get_state_fct -- (0, 0), and
        # so an empty array, for every propagator that doesn't declare one
        trailed_nb, hint_nb = _get_state_sz(compute_domains_fct, domains_arr, parameters)
        prop_state_arr = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
        report_idx = trailed_nb if _reports_changes(compute_domains_fct) else -1
        status = self._call(compute_domains_fct, domains_arr, parameters_arr, prop_state_arr, report_idx)
        # A propagator that is not idempotent is rescheduled by the engine after every call that changed a
        # domain, so its outcome is the outcome of that iteration rather than of any single call; asserting
        # one call would be asserting something the solver never observes.
        if not _is_idempotent(compute_domains_fct):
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
        Calls a propagator the way bc_algorithm does, and holds it to what it reports about itself.

        A propagator that declares PROP_FLAG_REPORTS_CHANGES answers, in the first cell of its state
        block's hint suffix, whether it wrote any domain; the engine takes a 0 there as licence to skip
        update_domains entirely. Nothing in the engine checks that answer -- it cannot, since checking is
        the scan it is trying to avoid -- so a propagator that reports 0 after narrowing something loses
        that pruning silently, and the search quietly explores more of the tree, or returns a wrong answer
        if the write it dropped was the one that failed the node. This is where that contract is checked,
        against the propagator's own curated cases, on every call rather than only the first.

        Only the unsafe direction is an error. Reporting a change that did not happen costs the scan the
        propagator would have paid anyway, which is why the engine pre-sets the cell to 1: a propagator
        that forgets to answer is merely slow.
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
        Holds a propagator that carries a live set across calls to what a propagator without one concludes.

        A propagator whose state block summarises its variables -- which of them are still undecided, and
        what the decided ones have already contributed -- rebuilds none of that per call, which is sound
        only because domains narrow monotonically inside a branch. So the thing to check is not any one
        call but a *chain* of them: narrow a little at a time, let one state block follow the chain, and
        demand at each step that it agrees -- status, every bound, and the change report -- with a
        propagator handed the same domains and a block it has never seen.

        With backtrack set, the chain also does what the solver does at a choice point: descend, then
        restore the trailed prefix and the bounds and descend differently. Only the prefix is restored,
        because only the prefix is trailed -- the permutation behind it is left exactly as the abandoned
        subtree permuted it, which is sound only because a departing element is parked past the end of the
        live prefix rather than dropped. Nothing else in these tests can see that.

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
        report_idx = trailed_nb if _reports_changes(compute_domains_fct) else -1
        parameters_arr = np.array(parameters, dtype=np.int32)
        warm_state = np.zeros(trailed_nb + hint_nb, dtype=np.int32)
        n = len(domains)

        def narrow(doms: np.ndarray) -> None:
            # only ever narrow: a widening is something the engine never does inside a branch, and every
            # live set here is unsound without that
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
            assert warm_status == cold_status, f"{label}: status {warm_status} with a live set, {cold_status} without"
            assert np.array_equal(doms, cold_domains), (
                f"{label}: {doms.tolist()} with a live set, {cold_domains.tolist()} without"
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
        Holds one call of a propagator, from a fresh state block, to what enumerating the box says.

        The propagator must never prune a value of some solution, never fail while a solution exists, never leave
        a domain empty without failing, and only claim entailment when every point left in the narrowed box is a solution. When it declares itself
        idempotent, a second call with the same state block must narrow nothing, since the engine never wakes
        it on its own changes; otherwise it is run to its fixpoint, as the engine would. The change report is
        checked on every call.

        The explain function of the propagator is checked on every call too (design/proposals/lcg.md, 7.2): see
        _assert_explanations. On the box of the test, the explanation box of the first call is the box itself, so
        the explanations are checked again on a sub-box: there, the solutions of the box that are not in the sub-box
        show an explanation that is too short.

        A propagator that relies on another constraint being posted alongside (element_l_eq_alldifferent on an
        alldifferent, say) is held to the conjunction: only the points satisfying the assumption count, and a box
        without any is skipped, since the other constraint fails it.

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
        report_idx = trailed_nb if _reports_changes(compute_domains_fct) else -1
        status = self._call(compute_domains_fct, domains, parameters_arr, state, report_idx)
        explain_fct = _get_explain_fct(compute_domains_fct)
        box = np.array(bounds, dtype=np.int32)
        _assert_explanations(explain_fct, parameters_arr, box, box, domains, status, solutions)
        idempotent = _is_idempotent(compute_domains_fct)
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
        # a propagator only narrows: a widening gives back values that another propagator removed, and a row of the
        # implication trail of LCG that loosens its bound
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
        Holds one call of a propagator, from a fresh state block, to bounds consistency: the call fails only when the
        box has no solution, and each bound that it leaves is the value of a solution. Use it only for a propagator
        that tells that it is bounds consistent: the others can leave a bound with no support.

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
        report_idx = trailed_nb if _reports_changes(compute_domains_fct) else -1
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
        Calls a propagator on a sub-box of the box of a brute-force test, from a fresh state block and to its fixpoint
        when it is not idempotent, and checks the explanations of each call against the solutions of the box.

        The sub-box takes one value off each domain that has two values or more: the minimum for an even index, the
        maximum for an odd index.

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
        Calls a propagator on a box, from a fresh state block and to its fixpoint when it is not idempotent, and checks
        the explanations of each call against the solutions of the root box.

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
        report_idx = trailed_nb if _reports_changes(compute_domains_fct) else -1
        explain_fct = _get_explain_fct(compute_domains_fct)
        idempotent = _is_idempotent(compute_domains_fct)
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
        Calls a propagator on each sub-box of a root box, and checks the explanations of each call against the
        solutions of the root box (design/proposals/lcg.md, 7.2).

        An explanation that is too short lets a solution of the root box in, outside the box of the call. The
        sub-box check of assert_sound_against_brute_force sees only one sub-box; this check sees all of them, also
        those where a Boolean is 0.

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
        Holds the explanation of one literal, or of a failure, to the rows that a rule of the explain function gives.

        The brute-force checks find an explanation that is too short; this check finds one that is too long, such as
        the naive explanation.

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
    Holds the explanations of one propagator call to what enumerating the box says: the brute-force explanation test
    of design/proposals/lcg.md, 7.2.

    For each literal that the call set, and for the weakest literal that it made true on the same bound, the
    explanation must hold in the box that the call read, and each solution inside the root box cut by the explanation
    must satisfy the literal. For a failure, no solution may be inside that box.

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
        row_nb = explain_fct(before.copy(), parameters, var_idx, side, value, out)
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
    Returns the explain function of the propagator implemented by a compute_domains function, by the same
    by-identity lookup as _is_idempotent; unknown functions (a test-local one, say) get explain_naive.
    """
    for algorithm, fct in enumerate(COMPUTE_DOMAINS_FCTS):
        if fct is compute_domains_fct:
            return EXPLAIN_FCTS[algorithm]
    return explain_naive


def _is_idempotent(compute_domains_fct: Callable) -> bool:
    """
    Returns whether the propagator implemented by a compute_domains function reaches its own fixpoint in one
    call; unknown functions (a test-local one, say) are treated as idempotent.
    """
    for algorithm, fct in enumerate(COMPUTE_DOMAINS_FCTS):
        if fct is compute_domains_fct:
            return bool(ALGORITHM_FLAGS[algorithm] & PROP_FLAG_IDEMPOTENT)
    return True


def _reports_changes(compute_domains_fct: Callable) -> bool:
    """
    Returns whether the propagator answers the engine about what it changed, by the same by-identity
    lookup as _is_idempotent; unknown functions (a test-local one, say) do not.
    """
    for algorithm, fct in enumerate(COMPUTE_DOMAINS_FCTS):
        if fct is compute_domains_fct:
            return bool(ALGORITHM_FLAGS[algorithm] & PROP_FLAG_REPORTS_CHANGES)
    return False


def _get_state_sz(compute_domains_fct: Callable, domains_arr: np.ndarray, parameters: list[int]) -> tuple[int, int]:
    """
    Returns the (trailed_nb, hint_nb) size of a compute_domains function's state block, by the same
    by-identity lookup as _is_idempotent; unknown functions (a test-local one, say) get none.
    """
    for algorithm, fct in enumerate(COMPUTE_DOMAINS_FCTS):
        if fct is compute_domains_fct:
            return GET_STATE_FCTS[algorithm](len(domains_arr), parameters)
    return 0, 0
