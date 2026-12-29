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
import json
import random
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, LOG_LEVEL_ERROR, SAVED_VALUE_NONE
from nucs.examples.golomb.golomb_problem import GolombProblem
from nucs.examples.quasigroup.quasigroup_problem import QuasigroupProblem
from nucs.examples.queens.queens_problem import QueensProblem
from nucs.examples.tsp.tsp_problem import TSPProblem
from nucs.heuristics.heuristics import (
    DOM_HEURISTIC_MAX_VALUE,
    DOM_HEURISTIC_MID_VALUE,
    DOM_HEURISTIC_SPLIT_LOW,
    VAR_HEURISTIC_DOM_WDEG,
    VAR_HEURISTIC_SMALLEST_DOMAIN,
)
from nucs.problems.problem import Problem
from nucs.propagators.propagators import (
    ALG_ADD_C_EQ,
    ALG_ALLDIFFERENT,
    ALG_LEQ_C,
    ALG_LEQ_C_IMP,
    ALG_LEQ_C_REIF,
    ALG_LINEAR_LEQ_C,
    ALG_NEQ,
)
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.choicepoints import (
    CHOICEPOINT_ITRAIL_MARK,
)
from nucs.solvers.lcg import lcg_solver
from nucs.solvers.lcg.implication_trail import (
    ITRAIL_NODE,
    REASON_DECISION,
    REASON_PROPAGATOR,
    REASON_ROOT,
    allocate_itrail,
    itrail_push,
)
from nucs.solvers.lcg.lcg_solver import LcgSolver, save_bound_values
from nucs.solvers.neighborhoods import RandomNeighborhood
from nucs.solvers.restart_policies import RESTART_LUBY, RestartPolicy
from nucs.solvers.searches import Search
from nucs.solvers.solver import OPTIM_PRUNE, OPTIM_RESET
from nucs.solvers.tree_search_solver import (
    SEARCH_CONTROL_RESTART_LIMIT,
    SOLVER_INTERRUPTED,
    SOLVER_RESTART,
    SOLVER_SOLUTION,
    TreeSearchSolver,
)
from nucs.statistics import (
    STATS_IDX_SOLUTION_NB,
    STATS_IDX_SOLVER_CHOICE_NB,
    STATS_IDX_SOLVER_ELAPSED_TIME,
    STATS_IDX_SOLVER_RESTART_NB,
    STATS_LBL_SOLUTION_NB,
    STATS_LCG_IDX_DELETED_CLAUSE_NB,
    STATS_LCG_IDX_REDUCTION_NB,
    STATS_LCG_LBL_BACKJUMP_LEVEL_NB,
    STATS_LCG_LBL_CLAUSE_EXPLANATION_NB,
    STATS_LCG_LBL_CONFLICT_NB,
    STATS_LCG_LBL_LEARNED_LBD_SUM,
    STATS_LCG_LBL_LEARNED_LIT_NB,
    STATS_LCG_LBL_PROPAGATOR_EXPLANATION_NB,
)
from tests.propagators.propagator_test import random_bounds
from tests.solvers.backtrack.test_bc_algorithm import random_problem_with_copies


def run_queens_find_all(solver_class: Callable[..., TreeSearchSolver]) -> tuple[TreeSearchSolver, list]:
    solver = solver_class(QueensProblem(7))
    return solver, [solution.tolist() for solution in solver.find_all()]


def run_queens_two_searches(solver_class: Callable[..., TreeSearchSolver]) -> tuple[TreeSearchSolver, list]:
    # a sequential search: the first search branches on the first half of the queens, the second on the rest
    searches = [
        Search(decision_variables=range(4), var_heuristic=VAR_HEURISTIC_SMALLEST_DOMAIN),
        Search(decision_variables=range(4, 8), dom_heuristic=DOM_HEURISTIC_SPLIT_LOW),
    ]
    solver = solver_class(QueensProblem(8), searches=searches)
    return solver, [solution.tolist() for solution in solver.find_all()]


def run_quasigroup_restarts(solver_class: Callable[..., TreeSearchSolver]) -> tuple[TreeSearchSolver, list]:
    # dom/wdeg, last-conflict and restarts: the weights and the search control live across the descents
    solver = solver_class(
        QuasigroupProblem(5, 8, True),
        searches=[Search(var_heuristic=VAR_HEURISTIC_DOM_WDEG, dom_heuristic=DOM_HEURISTIC_SPLIT_LOW)],
        restart_policy=RestartPolicy(RESTART_LUBY, 2),  # 14 restarts in 101 choices
        last_conflict=True,
    )
    solution = next(solver.solve(), None)
    assert solver.statistics[STATS_IDX_SOLVER_RESTART_NB] > 0  # the case must exercise the restarts
    return solver, [None if solution is None else solution.tolist()]


def run_tsp_find_best(solver_class: Callable[..., TreeSearchSolver]) -> tuple[TreeSearchSolver, list]:
    # the first 9 cities of gr17: the conflicts explain circuit_chains, and the deletion explains its later passes
    with open("datasets/examples/tsp/gr17.json", "r") as json_file:
        costs = [row[:9] for row in json.load(json_file)["costs"][:9]]
    problem = TSPProblem(costs)
    solver = solver_class(problem)
    solution = solver.find_best(problem.total_cost, DOMAIN_MIN)
    # two optimal tours can differ: compare the optimum only
    return solver, [None if solution is None else int(solution[problem.total_cost])]


class TestLcgSolver:
    @pytest.mark.parametrize(
        "run",
        [
            run_queens_find_all,
            run_queens_two_searches,
            lambda solver_class: run_golomb_find_best(solver_class, OPTIM_PRUNE),
            lambda solver_class: run_golomb_find_best(solver_class, OPTIM_RESET),
            run_quasigroup_restarts,
            run_tsp_find_best,
        ],
        ids=[
            "find_all",
            "two_searches",
            "find_best_prune",
            "find_best_reset",
            "restarts_last_conflict",
            "tsp_find_best",
        ],
    )
    def test_same_answers_as_backtrack_solver(
        self, run: Callable[[Callable[..., TreeSearchSolver]], tuple[TreeSearchSolver, list]]
    ) -> None:
        # LcgSolver learns a clause at each conflict and jumps back: its tree differs from BacktrackSolver, but the
        # solutions and the optima are the same. The debug mode replays the trail and checks the explanations at each
        # node.
        _, backtrack_solutions = run(BacktrackSolver)
        _, lcg_solutions = run(partial(LcgSolver, debug=True))
        assert sorted(lcg_solutions) == sorted(backtrack_solutions)

    def test_save_bound_values(self) -> None:
        # x0 = 4 has rows above the mark: saved; x1 has a row above it but is not bound: not saved; x2 = 3 has its row
        # below the mark: it stays bound, and its saved value does not change
        state = np.array([4, 4, 0, 5, 3, 3], dtype=np.int32)  # the domains are the head of state
        itrail, itrail_top, itrail_last = allocate_itrail(3)
        itrail_sz = 0
        for var_side, value in [((2 << 1) | DOMAIN_MIN, 3), ((0 << 1) | DOMAIN_MIN, 4), ((1 << 1) | DOMAIN_MAX, 5)]:
            itrail_sz = itrail_push(itrail, itrail_last, itrail_sz, var_side, value, 1, REASON_DECISION, -1, -1, -1)
        itrail_top[0] = itrail_sz
        saved_values = np.full(3, SAVED_VALUE_NONE, dtype=np.int64)
        save_bound_values(state, itrail, itrail_top, 1, saved_values)
        assert saved_values.tolist() == [4, SAVED_VALUE_NONE, SAVED_VALUE_NONE]

    def test_run_search_loop_saves_the_values_at_a_backjump_and_a_restart(self) -> None:
        # the search restarts at its first failure: the backjump saved the values that it unbound, and the restart saves
        # the values that the path binds
        problem = QueensProblem(8)
        solver = LcgSolver(problem, log_level=LOG_LEVEL_ERROR)
        solver.search_control[SEARCH_CONTROL_RESTART_LIMIT] = 1
        assert solver._run_search_loop() == SOLVER_RESTART
        domains = solver.domains
        bound = domains[:, DOMAIN_MIN] == domains[:, DOMAIN_MAX]
        assert bound.any()
        assert (solver.saved_values[bound] == domains[bound, DOMAIN_MIN]).all()
        assert (solver.saved_values[~bound] != SAVED_VALUE_NONE).any()

    def test_run_search_loop_records_the_decisions_and_the_propagations(self) -> None:
        problem = Problem([(0, 1), (0, 1)])
        problem.add_propagator(ALG_ALLDIFFERENT, range(2))
        solver = LcgSolver(problem, debug=True)
        assert solver._run_search_loop() == SOLVER_SOLUTION
        assert solver.domains[:, DOMAIN_MIN].tolist() == [0, 1]
        # choice point 0 branches on [x0 <= 0] at row 0; at choice point 1, alldifferent sets [x1 >= 1] in a call that
        # starts at row 1
        assert solver.itrail_top.tolist() == [2]
        assert solver.itrail[:2, :ITRAIL_NODE].tolist() == [
            [0 << 1 | DOMAIN_MAX, 0, -1, 1, REASON_DECISION, -1, -1, -1],
            [1 << 1 | DOMAIN_MIN, 1, -1, 1, REASON_PROPAGATOR, 0, 1, 1],
        ]
        assert solver.choicepoints[0, CHOICEPOINT_ITRAIL_MARK] == 0
        assert solver._backtrack()
        solver.interrupt()  # the loop stops after the analysis of the nogood of the solution, before it propagates
        assert solver._run_search_loop() == SOLVER_INTERRUPTED
        # the nogood [x0 <= 0] gives the unit clause [x0 >= 1]: the search jumps back to level 0, where the clause sets
        # it for the rest of the search
        assert solver.choicepoint_top.tolist() == [0]
        assert solver.itrail_top.tolist() == [1]
        assert solver.itrail[0, :ITRAIL_NODE].tolist() == [0 << 1 | DOMAIN_MIN, 1, -1, 0, REASON_ROOT, -1, -1, -1]
        assert solver.itrail_last.tolist() == [0, -1, -1, -1]

    # below and at 14, the room of a call on 6 queens: 2 x 6, and the 2 rows of ITRAIL_STEP_ROW_NB
    @pytest.mark.parametrize("row_nb", [1, 13, 14])
    def test_find_all_the_implication_trail_grows_rather_than_overruns(self, row_nb: int) -> None:
        # a propagation that stops for room continues: the counters and the solutions do not change
        expected_solver = LcgSolver(QueensProblem(6), debug=True)
        expected_solutions = [solution.tolist() for solution in expected_solver.find_all()]
        assert expected_solutions == [solution.tolist() for solution in BacktrackSolver(QueensProblem(6)).find_all()]
        solver = LcgSolver(QueensProblem(6), debug=True)
        solver.itrail = solver.itrail[:row_nb].copy()
        assert [solution.tolist() for solution in solver.find_all()] == expected_solutions
        assert len(solver.itrail) > row_nb  # it did have to grow
        expected_solver.statistics[STATS_IDX_SOLVER_ELAPSED_TIME] = 0
        solver.statistics[STATS_IDX_SOLVER_ELAPSED_TIME] = 0
        assert solver.statistics.tolist() == expected_solver.statistics.tolist()

    def test_find_all_the_itrail_marks_grow_with_the_stack(self) -> None:
        # the marks of the implication trail are a column of the stack, so a growth keeps them; the level stamps grow
        # with it
        backtrack_solutions = [solution.tolist() for solution in BacktrackSolver(QueensProblem(7)).find_all()]
        solver = LcgSolver(QueensProblem(7), debug=True)
        solver.choicepoints = solver.choicepoints[:4].copy()
        solver.level_stamps = solver.level_stamps[:4].copy()
        assert [solution.tolist() for solution in solver.find_all()] == backtrack_solutions
        assert len(solver.choicepoints) > 4  # it did have to grow
        assert len(solver.level_stamps) == len(solver.choicepoints)

    @pytest.mark.parametrize(
        "run",
        [
            lambda solver_class: run_queens_mid_value_find_all(solver_class),
            lambda solver_class: run_golomb_mid_value_find_best(solver_class),
        ],
        ids=["find_all", "find_best"],
    )
    def test_interior_eq_gives_the_same_answers_as_backtrack_solver(
        self, run: Callable[[Callable[..., TreeSearchSolver]], tuple[TreeSearchSolver, list]]
    ) -> None:
        # an interior EQ is two literals on two choice points: the tree changes, but not the solutions or the optimum
        backtrack_solver, backtrack_solutions = run(BacktrackSolver)
        lcg_solver, lcg_solutions = run(partial(LcgSolver, debug=True))
        assert sorted(lcg_solutions) == sorted(backtrack_solutions)
        assert lcg_solver.statistics[STATS_IDX_SOLUTION_NB] == backtrack_solver.statistics[STATS_IDX_SOLUTION_NB]
        # the case must exercise the second literals: a tree of binary choices has more choices than a ternary one
        assert (
            lcg_solver.statistics[STATS_IDX_SOLVER_CHOICE_NB] > backtrack_solver.statistics[STATS_IDX_SOLVER_CHOICE_NB]
        )

    def test_run_search_loop_records_the_two_literals_of_an_interior_eq(self) -> None:
        problem = Problem([(0, 2)])
        searches = [Search(dom_heuristic=DOM_HEURISTIC_MID_VALUE)]
        solver = LcgSolver(problem, searches=searches, debug=True)
        assert solver._run_search_loop() == SOLVER_SOLUTION
        assert solver.domains[:, DOMAIN_MIN].tolist() == [1]
        # x0 = 1 is [x0 <= 1] at choice point 1, then [x0 >= 1] at choice point 2
        assert solver.itrail_top.tolist() == [2]
        assert solver.itrail[:2, :ITRAIL_NODE].tolist() == [
            [0 << 1 | DOMAIN_MAX, 1, -1, 1, REASON_DECISION, -1, -1, -1],
            [0 << 1 | DOMAIN_MIN, 1, -1, 2, REASON_DECISION, -1, -1, -1],
        ]
        # each choice point holds the row of the implication trail where its level ends
        assert solver.choicepoints[:2, CHOICEPOINT_ITRAIL_MARK].tolist() == [0, 1]
        assert solver.statistics[STATS_IDX_SOLVER_CHOICE_NB] == 2
        # the values come in the order of BacktrackSolver: the middle, then below it, then above it
        solutions = [solution.tolist() for solution in LcgSolver(problem, searches=searches, debug=True).solve()]
        assert solutions == [solution.tolist() for solution in BacktrackSolver(problem, searches=searches).solve()]
        assert solutions == [[1], [0], [2]]

    def test_run_search_loop_drops_a_second_literal_that_the_propagation_made_false(self) -> None:
        problem = Problem([(0, 4), (2, 2)])
        problem.add_propagator(ALG_ALLDIFFERENT, range(2))
        searches = [Search(decision_variables=[0], dom_heuristic=DOM_HEURISTIC_MID_VALUE)]
        solver = LcgSolver(problem, searches=searches, debug=True)
        assert solver._run_search_loop() == SOLVER_SOLUTION
        assert solver.domains[:, DOMAIN_MIN].tolist() == [0, 2]
        # [x0 <= 2] at choice point 1; alldifferent sets [x0 <= 1], so [x0 >= 2] is false and opens no choice point;
        # then [x0 <= 0] at choice point 2
        assert solver.itrail_top.tolist() == [3]
        assert solver.itrail[:3, :ITRAIL_NODE].tolist() == [
            [0 << 1 | DOMAIN_MAX, 2, -1, 1, REASON_DECISION, -1, -1, -1],
            [0 << 1 | DOMAIN_MAX, 1, 0, 1, REASON_PROPAGATOR, 0, 1, 0],
            [0 << 1 | DOMAIN_MAX, 0, 1, 2, REASON_DECISION, -1, -1, -1],
        ]
        solutions = [solution.tolist() for solution in LcgSolver(problem, searches=searches, debug=True).solve()]
        assert solutions == [solution.tolist() for solution in BacktrackSolver(problem, searches=searches).solve()]

    @pytest.mark.parametrize(
        "run",
        [
            run_queens_find_all,
            lambda solver_class: run_golomb_find_best(solver_class, OPTIM_PRUNE),
            run_quasigroup_restarts,
        ],
        ids=["find_all", "find_best_prune", "restarts_last_conflict"],
    )
    def test_same_answers_with_frequent_reductions(
        self,
        run: Callable[[Callable[..., TreeSearchSolver]], tuple[TreeSearchSolver, list]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # a reduction every few conflicts deletes clauses while trail rows have clauses as reasons: a clause that a
        # reason names must stay, with its new number
        monkeypatch.setattr(lcg_solver, "REDUCTION_FIRST", 4)
        monkeypatch.setattr(lcg_solver, "REDUCTION_INCREMENT", 1)
        _, backtrack_solutions = run(BacktrackSolver)
        solver, lcg_solutions = run(partial(LcgSolver, debug=True))
        assert sorted(lcg_solutions) == sorted(backtrack_solutions)
        lcg_statistics = solver.lcg_statistics  # type: ignore[attr-defined]
        assert lcg_statistics[STATS_LCG_IDX_REDUCTION_NB] > 1  # the case must reduce, and more than once
        assert lcg_statistics[STATS_LCG_IDX_DELETED_CLAUSE_NB] > 0

    def test_find_all_with_frequent_reductions_finds_each_solution_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # the clause of a solution is the only record of it: a reduction that deleted it let the search find a solution
        # of queens 8 again (93 solutions). The median value makes interior EQ decisions.
        monkeypatch.setattr(lcg_solver, "REDUCTION_FIRST", 4)
        monkeypatch.setattr(lcg_solver, "REDUCTION_INCREMENT", 1)
        searches = [Search(var_heuristic=VAR_HEURISTIC_SMALLEST_DOMAIN, dom_heuristic=DOM_HEURISTIC_MID_VALUE)]
        expected = sorted(
            tuple(solution.tolist()) for solution in BacktrackSolver(QueensProblem(8), searches=searches).find_all()
        )
        solver = LcgSolver(QueensProblem(8), searches=searches, debug=True)
        assert sorted(tuple(solution.tolist()) for solution in solver.find_all()) == expected
        assert solver.lcg_statistics[STATS_LCG_IDX_DELETED_CLAUSE_NB] > 0

    def test_clauses_against_brute_force(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The clauses of the problem on small boxes, with a propagator. The second search must have them too: each search
        # empties the store. Frequent reductions must keep them.
        monkeypatch.setattr(lcg_solver, "REDUCTION_FIRST", 2)
        monkeypatch.setattr(lcg_solver, "REDUCTION_INCREMENT", 1)
        rng = random.Random(20261228)
        reduction_nb = 0
        for _ in range(100):
            bounds = [(lo, lo + rng.randint(0, 3)) for lo in (rng.randint(-2, 2) for _ in range(4))]
            clauses = [
                [(rng.randrange(8), rng.randint(-3, 6)) for _ in range(rng.randint(1, 4))]
                for _ in range(rng.randint(1, 8))
            ]
            problem = Problem(bounds)
            problem.add_propagator(ALG_NEQ, [0, 1], [0])
            expected = [
                point
                for point in itertools.product(*[range(lo, hi + 1) for lo, hi in bounds])
                if point[0] != point[1]
                and all(
                    any(point[b >> 1] >= v if b & 1 == DOMAIN_MIN else point[b >> 1] <= v for b, v in clause)
                    for clause in clauses
                )
            ]
            solver = LcgSolver(problem, debug=True, log_level=LOG_LEVEL_ERROR, clauses=clauses)
            for _ in range(2):
                found = sorted(tuple(solution.tolist()) for solution in solver.find_all())
                assert found == expected, f"{bounds} {clauses}"
            for mode in (OPTIM_PRUNE, OPTIM_RESET):  # the reset goes back to the root, where the unit clauses hold
                best = solver.find_best(3, DOMAIN_MIN, mode)
                assert (None if best is None else best[3]) == min((x[3] for x in expected), default=None)
            reduction_nb += solver.lcg_statistics[STATS_LCG_IDX_REDUCTION_NB]
        assert reduction_nb > 100

    def test_find_all_with_copies_against_brute_force(self) -> None:
        # the write-back of copies writes rows and can fail after some of them: the debug mode checks these rows and the
        # explanation of the failure
        rng = random.Random(20261113)
        for _ in range(200):
            problem, bounds, is_solution = random_problem_with_copies(rng)
            expected = sorted(
                point for point in itertools.product(*[range(lo, hi + 1) for lo, hi in bounds]) if is_solution(point)
            )
            found = sorted(tuple(solution.tolist()) for solution in LcgSolver(problem, debug=True).find_all())
            assert found == expected, f"{bounds} {problem.propagators}"

    @pytest.mark.parametrize(
        "algorithm,variable_lists,holds",
        [
            (ALG_LEQ_C, [[1, 1]], lambda x, y, c: x <= y + c),
            (ALG_ADD_C_EQ, [[1, 1]], lambda x, y, c: x + c == y),
            (ALG_LEQ_C_REIF, [[0, 1, 1], [0, 0, 1], [0, 1, 0], [0, 0, 0]], lambda b, x, y, c: b == (x <= y + c)),
            (ALG_LEQ_C_IMP, [[0, 1, 1], [0, 0, 1], [0, 1, 0], [0, 0, 0]], lambda b, x, y, c: b == 0 or x <= y + c),
        ],
        ids=["leq_c", "add_c_eq", "leq_c_reif", "leq_c_imp"],
    )
    def test_find_all_with_copies_in_a_comparison_against_brute_force(
        self, algorithm: int, variable_lists: list[list[int]], holds: Callable[..., bool]
    ) -> None:
        # the call succeeds and the write-back of the copies fails: the explanation cannot say that x and y are too far
        # from each other, because their domains are the same
        for variables, c, bounds in itertools.product(variable_lists, range(-2, 3), [(0, 0), (1, 1), (0, 1)]):
            problem = Problem([bounds, (0, 3)])
            problem.add_propagator(algorithm, variables, [c])
            points = itertools.product(range(bounds[0], bounds[1] + 1), range(4))
            expected = [point for point in points if holds(*[point[v] for v in variables], c)]
            solver = LcgSolver(problem, debug=True, log_level=LOG_LEVEL_ERROR)
            assert sorted(tuple(solution.tolist()) for solution in solver.find_all()) == expected, f"{variables} {c}"

    @pytest.mark.parametrize("mode", [None, OPTIM_PRUNE, OPTIM_RESET])
    def test_random_problems_against_brute_force(self, mode: str | None) -> None:
        # the search depends on the clauses: a clause that removes a solution changes the answer. Small random problems
        # give short clauses: enumerate, or minimize x0 in both modes, and compare with brute force.
        rng = random.Random(20261115)
        for _ in range(100):
            problem, bounds, is_solution = random_small_problem(rng)
            expected = sorted(
                point for point in itertools.product(*[range(lo, hi + 1) for lo, hi in bounds]) if is_solution(point)
            )
            solver = LcgSolver(problem, debug=True)
            if mode is None:
                found = sorted(tuple(solution.tolist()) for solution in solver.find_all())
                assert found == expected, f"{bounds} {problem.propagators}"
            else:
                solution = solver.find_best(0, DOMAIN_MIN, mode=mode)
                assert (solution is None) == (not expected), f"{bounds} {problem.propagators}"
                if solution is not None:
                    assert solution[0] == min(point[0] for point in expected), f"{bounds} {problem.propagators}"
                    assert tuple(solution.tolist()) in expected

    @pytest.mark.parametrize("mode", [OPTIM_PRUNE, OPTIM_RESET])
    def test_random_problems_with_a_neighborhood_against_brute_force(self, mode: str) -> None:
        # The fixings of a neighborhood are assumptions: a clause learned under them has their negation, so it stays
        # true in the next neighborhoods, and the empty clause proves the optimum. A fixing at the root would be a fact
        # of level 0: its clauses would remove solutions of the next neighborhoods, and the search would prove a wrong
        # optimum. The Luby restarts grow, so each search ends with a proof.
        rng = random.Random(20261219)
        for _ in range(100):
            problem, bounds, is_solution = random_small_problem(rng)
            expected = [
                point for point in itertools.product(*[range(lo, hi + 1) for lo, hi in bounds]) if is_solution(point)
            ]
            solver = LcgSolver(
                problem,
                restart_policy=RestartPolicy(RESTART_LUBY, 1),
                debug=True,
                neighborhood=RandomNeighborhood(range(1, len(bounds)), 50, seed=rng.randrange(100)),
            )
            solution = solver.find_best(0, DOMAIN_MIN, mode=mode)
            assert not solver.interrupted
            assert (solution is None) == (not expected), f"{bounds} {problem.propagators}"
            if solution is not None:
                assert solution[0] == min(point[0] for point in expected), f"{bounds} {problem.propagators}"
                assert tuple(solution.tolist()) in expected

    @pytest.mark.parametrize(
        "mark_nb,fix_percentage,length,mode",
        [(6, 40, 17, OPTIM_PRUNE), (6, 40, 17, OPTIM_RESET), (7, 20, 25, OPTIM_PRUNE)],
    )
    def test_find_best_with_a_neighborhood_stores_the_clauses_of_the_neighborhoods(
        self, mark_nb: int, fix_percentage: int, length: int, mode: str
    ) -> None:
        # A conflict with no UIP at the level of the assumptions ends the neighborhood, and its clause, which asserts
        # nothing, goes to the store. The debug mode checks the rows of the assumptions and each explanation. The small
        # random problems give no such conflict; Golomb 6 gives some in each mode. In OPTIM_PRUNE, Golomb 7 also gets one in
        # the backjump after a solution, which must restart and not end the search.
        problem = GolombProblem(mark_nb)
        solver = LcgSolver(
            problem,
            restart_policy=RestartPolicy(RESTART_LUBY, 2),
            debug=True,
            neighborhood=RandomNeighborhood(range(problem.domain_nb), fix_percentage),
        )
        solution = solver.find_best(problem.length_idx, DOMAIN_MIN, mode=mode)
        assert solution is not None
        assert solution[problem.length_idx] == length
        assert not solver.interrupted
        # the empty clause of the proof also asserts nothing
        assert any(literals and assertion_level == -1 for literals, _, assertion_level, _ in solver.learned_clauses())

    @pytest.mark.parametrize("mode", [OPTIM_PRUNE, OPTIM_RESET])
    def test_optimize_yields_only_improving_solutions(self, mode: str) -> None:
        # minimize y, with x1 <= y and x2 <= y. The first solution has y = 3, and its clause forbids only x1 = 3: the
        # bound y <= 2, applied again after each backjump, forbids x1 = 2, x2 = 3, y = 3
        problem = Problem([(0, 3), (0, 3), (0, 3)])
        x1, x2, y = range(3)
        problem.add_propagator(ALG_LEQ_C, [x1, y], [0])
        problem.add_propagator(ALG_LEQ_C, [x2, y], [0])
        searches = [
            Search(decision_variables=[x1, x2], dom_heuristic=DOM_HEURISTIC_MAX_VALUE),
            Search(decision_variables=[y]),
        ]
        solver = LcgSolver(problem, searches=searches, debug=True)
        objectives = [int(solution[y]) for solution in solver.optimize(y, DOMAIN_MIN, mode)]
        assert objectives == sorted(set(objectives), reverse=True)  # each one improves on the previous one
        assert objectives[-1] == 0

    def test_find_all_the_clause_store_grows(self) -> None:
        # a conflict whose clause has no room waits in pending_conflict while the store grows: the answers are the same
        expected = sorted(tuple(solution.tolist()) for solution in BacktrackSolver(QueensProblem(7)).find_all())
        solver = LcgSolver(QueensProblem(7), debug=True)
        solver.clause_lits = solver.clause_lits[: len(solver.learned) + 1].copy()
        solver.nodes = solver.nodes[: len(solver.clause_lits)].copy()  # the nodes grow with the literals
        solver.clause_start = solver.clause_start[:3].copy()
        solver.watches = solver.watches[:4].copy()
        solver.unit_lits = solver.unit_lits[:1].copy()
        solver.clause_log_info = solver.clause_log_info[:2].copy()
        assert sorted(tuple(solution.tolist()) for solution in solver.find_all()) == expected
        assert len(solver.clause_start) > 3 and len(solver.clause_log_info) > 2  # they did have to grow
        assert len(solver.nodes) == len(solver.clause_lits) > len(solver.learned) + 1

    def test_statistics_count_the_learned_clauses(self) -> None:
        # the learning counters agree with the logged clauses; queens 6 learns 36 clauses (an LBD sum of 70 for 154
        # literals), and its search is deterministic
        solver = LcgSolver(QueensProblem(6), debug=True)
        assert len(list(solver.find_all())) == 4
        statistics = solver.get_statistics_as_dictionary()
        clauses = solver.learned_clauses()
        literal_nb = sum(len(literals) for literals, _, _, _ in clauses)
        asserting_clause_nb = sum(1 for _, _, assertion_level, _ in clauses if assertion_level >= 0)
        assert statistics[STATS_LBL_SOLUTION_NB] == 4  # the statistics of TreeSearchSolver are still there
        assert statistics[STATS_LCG_LBL_CONFLICT_NB] == len(clauses) == 36
        assert statistics[STATS_LCG_LBL_LEARNED_LIT_NB] == literal_nb == 154
        # an asserting clause has at least one level, and at most one for each literal
        assert asserting_clause_nb <= statistics[STATS_LCG_LBL_LEARNED_LBD_SUM] == 70 < literal_nb
        # each conflict is at the level of the search, and the backjump goes from there to the assertion level
        assert (
            statistics[STATS_LCG_LBL_BACKJUMP_LEVEL_NB]
            == 35
            == sum(level - assertion_level for _, level, assertion_level, _ in clauses if assertion_level >= 0)
        )
        assert statistics[STATS_LCG_LBL_CLAUSE_EXPLANATION_NB] > 0
        # the problem has only alldifferent propagators
        explanation_nb = statistics[STATS_LCG_LBL_PROPAGATOR_EXPLANATION_NB]
        assert explanation_nb > 0
        assert statistics[f"{STATS_LCG_LBL_PROPAGATOR_EXPLANATION_NB}_ALLDIFFERENT"] == explanation_nb

    def test_debug_mode_finds_an_implication_trail_that_does_not_agree_with_the_state(self) -> None:
        solver = LcgSolver(QueensProblem(4), debug=True)
        solver.itrail_last[0] = 0  # the implication trail is empty, so no chain can end at a row
        with pytest.raises(AssertionError, match="at row 0 of 0"):
            solver._run_search_loop()


def run_golomb_find_best(solver_class: Callable[..., TreeSearchSolver], mode: str) -> tuple[TreeSearchSolver, list]:
    problem = GolombProblem(6)
    solver = solver_class(problem)
    solution = solver.find_best(problem.length_idx, DOMAIN_MIN, mode=mode)
    return solver, [None if solution is None else solution.tolist()]


def run_queens_mid_value_find_all(solver_class: Callable[..., TreeSearchSolver]) -> tuple[TreeSearchSolver, list]:
    solver = solver_class(QueensProblem(7), searches=[Search(dom_heuristic=DOM_HEURISTIC_MID_VALUE)])
    return solver, [solution.tolist() for solution in solver.find_all()]


def run_golomb_mid_value_find_best(solver_class: Callable[..., TreeSearchSolver]) -> tuple[TreeSearchSolver, list]:
    problem = GolombProblem(6)
    solver = solver_class(problem, searches=[Search(dom_heuristic=DOM_HEURISTIC_MID_VALUE)])
    solution = solver.find_best(problem.length_idx, DOMAIN_MIN)
    return solver, [None if solution is None else solution[problem.length_idx]]


def random_small_problem(
    rng: random.Random,
) -> tuple[Problem, list[tuple[int, int]], Callable[[tuple[int, ...]], bool]]:
    # five variables in small boxes, and four to seven constraints on two or three of them
    variable_nb = 5
    bounds = random_bounds(rng, variable_nb, 0, 3)
    problem = Problem(bounds)
    checks: list[Callable[[tuple[int, ...]], bool]] = []
    for _ in range(rng.randint(4, 7)):
        kind = rng.randrange(4)
        if kind == 0:
            x, y = rng.sample(range(variable_nb), 2)
            problem.add_propagator(ALG_NEQ, [x, y])
            checks.append(lambda point, x=x, y=y: point[x] != point[y])  # type: ignore[misc]
        elif kind == 1:
            x, y = rng.sample(range(variable_nb), 2)
            c = rng.randint(-2, 2)
            problem.add_propagator(ALG_LEQ_C, [x, y], [c])
            checks.append(lambda point, x=x, y=y, c=c: point[x] <= point[y] + c)  # type: ignore[misc]
        elif kind == 2:
            variables = rng.sample(range(variable_nb), 3)
            problem.add_propagator(ALG_ALLDIFFERENT, variables)
            checks.append(lambda point, vs=variables: len({point[v] for v in vs}) == 3)  # type: ignore[misc]
        else:
            variables = rng.sample(range(variable_nb), rng.randint(2, 3))
            coefficients = [rng.choice([-2, -1, 1, 2]) for _ in variables]
            c = rng.randint(-2, 5)
            problem.add_propagator(ALG_LINEAR_LEQ_C, variables, coefficients + [c])
            checks.append(
                lambda point, vs=variables, a=coefficients, c=c: sum(ai * point[v] for ai, v in zip(a, vs)) <= c  # type: ignore[misc]
            )
    return problem, bounds, lambda point: all(check(point) for check in checks)
