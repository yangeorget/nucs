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
import random

import numpy as np
import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, LOG_LEVEL_ERROR
from nucs.examples.all_interval_series.all_interval_series_problem import AllIntervalSeriesProblem
from nucs.examples.queens.queens_problem import QueensProblem
from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_LINEAR_LEQ_C
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.clause_store import (
    CLAUSES_ITRAIL_FULL,
    CLAUSES_PROPAGATED,
    LIT_NODE,
    NODE_KEY,
    NODE_NEXT,
    NODE_WATCH,
    STORE_CLAUSE_NB,
    STORE_LIT_NB,
    STORE_NODE_NB,
    STORE_UNIT_NB,
    attach_clause,
    bound_key,
    propagate_clauses,
    reduce_clause_store,
    simplify_clauses,
    store_clause,
    store_unit,
)
from nucs.solvers.lcg.implication_trail import (
    ITRAIL_NODE,
    ITRAIL_REASON_DATA,
    ITRAIL_REASON_KIND,
    ITRAIL_VALUE,
    ITRAIL_VAR_SIDE,
    REASON_CLAUSE,
    REASON_DECISION,
    REASON_ROOT,
    itrail_pop,
    itrail_push,
)
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.lcg.literals import LIT_VALUE, LIT_VAR_SIDE, LIT_WIDTH
from nucs.solvers.tree_search_solver import SOLVER_INTERRUPTED, SOLVER_NO_SOLUTION, SOLVER_SOLUTION
from nucs.statistics import STATS_IDX_SOLUTION_NB, STATS_IDX_SOLVER_CHOICE_NB, STATS_LCG_IDX_DELETED_CLAUSE_NB


def ge(variable: int, value: int) -> tuple[int, int]:
    return (variable << 1) | DOMAIN_MIN, value


def le(variable: int, value: int) -> tuple[int, int]:
    return (variable << 1) | DOMAIN_MAX, value


class TestClauseStore:
    @pytest.mark.parametrize(
        "clauses,expected_clauses,expected_units",
        [
            ([], [], []),
            ([[ge(0, 5), le(1, 3)]], [[ge(0, 5), le(1, 3)]], []),
            # x0 is in 0..9: a literal that is true at the root removes the clause, one that is false goes away
            ([[ge(0, 5), le(1, 3), ge(2, 0)], [ge(0, 5), le(1, 3), ge(2, 10)]], [[ge(0, 5), le(1, 3)]], []),
            # the weakest of the literals on the same bound stays
            ([[ge(0, 5), ge(0, 3), le(1, 3), le(1, 4)]], [[ge(0, 3), le(1, 4)]], []),
            # a clause with one literal left is a unit clause, also when two of its literals were the same
            ([[ge(0, 5), le(1, -1)], [le(2, 4), le(2, 4)]], [], [ge(0, 5), le(2, 4)]),
            # a clause with no literal left gives one literal that is false at the root
            ([[ge(1, 1), ge(2, 2)], [ge(0, 10), le(1, -1)]], [[ge(1, 1), ge(2, 2)]], [ge(0, 10)]),
        ],
    )
    def test_simplify_clauses(
        self,
        clauses: list[list[tuple[int, int]]],
        expected_clauses: list[list[tuple[int, int]]],
        expected_units: list[tuple[int, int]],
    ) -> None:
        lits, lit_nbs, units = simplify_clauses(clauses, np.array([[0, 9]] * 3, dtype=np.int32))
        ends = np.cumsum(lit_nbs)
        assert [[tuple(lit) for lit in lits[e - n : e].tolist()] for e, n in zip(ends, lit_nbs)] == expected_clauses
        assert [tuple(unit) for unit in units.tolist()] == expected_units

    def test_simplify_clauses_refuses_a_clause_with_no_literal(self) -> None:
        with pytest.raises(ValueError, match="at least one literal"):
            simplify_clauses([[ge(0, 5)], []], np.array([[0, 9]], dtype=np.int32))

    def test_attach_clause_watches_two_literals_that_are_not_false(self) -> None:
        solver = new_solver(3)
        clause, attached = add_clause(solver, [ge(0, 5), le(1, 3), ge(2, 1)])
        assert attached
        assert watched(solver, clause) == [ge(0, 5), le(1, 3)]
        # [x >= v] is watched on the upper bound of x, [x <= v] on its lower bound
        assert watches_of(solver, le(0, 0)[0]) == [clause << 1]
        assert watches_of(solver, ge(1, 0)[0]) == [(clause << 1) | 1]

    def test_attach_clause_sets_the_last_literal_that_is_not_false(self) -> None:
        # x0 <= 4 makes [x0 >= 5] false, so the clause sets [x1 <= 3]
        solver = new_solver(2)
        set_bound(solver, le(0, 4), 1)
        clause, attached = add_clause(solver, [ge(0, 5), le(1, 3)])
        assert attached
        assert solver.domains[1].tolist() == [0, 3]
        assert last_row(solver) == (le(1, 3), REASON_CLAUSE, clause)
        assert solver.clause_used[clause] == 0  # the assertion at the attach is not a use

    def test_attach_clause_watches_the_literals_that_became_false_last(self) -> None:
        # one literal is free: the second watch is the false literal whose row is the highest, [x2 >= 5] here
        solver = new_solver(3)
        set_bound(solver, le(1, 4), 1)
        set_bound(solver, le(2, 4), 2)
        clause, attached = add_clause(solver, [ge(1, 5), ge(2, 5), le(0, 3)])
        assert attached
        assert watched(solver, clause) == [le(0, 3), ge(2, 5)]

    def test_attach_clause_reports_a_clause_whose_literals_are_all_false(self) -> None:
        # the level violates the clause: the call returns false, and the clause gets its watches on the two literals
        # that became false last, so that it always has watches
        solver = new_solver(2)
        set_bound(solver, le(0, 4), 1)
        set_bound(solver, ge(1, 4), 1)
        clause, attached = add_clause(solver, [ge(0, 5), le(1, 3)])
        assert not attached
        assert watched(solver, clause) == [le(1, 3), ge(0, 5)]
        assert watches_of(solver, ge(1, 0)[0]) == [clause << 1]
        assert watches_of(solver, le(0, 0)[0]) == [(clause << 1) | 1]

    def test_attach_clause_of_false_literals_is_found_again_after_a_backjump(self) -> None:
        # the second clause has all its literals false when attached. A backjump to level 1 makes it unit; its watch of
        # [x0 >= 5] joins the node of the row of x0.max, after which the walks start: only a new walk of the row finds
        # the clause
        solver = new_solver(3)
        add_clause(solver, [ge(0, 5), le(2, 7)])
        saved = [(int(solver.itrail_top[0]), solver.state.copy())]
        set_bound(solver, le(0, 4), 1)
        assert propagate(solver) == CLAUSES_PROPAGATED
        saved.append((int(solver.itrail_top[0]), solver.state.copy()))
        set_bound(solver, le(1, 4), 2)
        assert propagate(solver) == CLAUSES_PROPAGATED
        clause, attached = add_clause(solver, [ge(0, 5), ge(1, 5)])
        assert not attached
        backtrack(solver, saved)
        assert propagate(solver) == CLAUSES_PROPAGATED
        assert solver.domains[1].tolist() == [5, 9]
        assert last_row(solver) == (ge(1, 5), REASON_CLAUSE, clause)

    def test_propagate_clauses_sets_the_last_literal(self) -> None:
        solver = new_solver(2)
        clause, _ = add_clause(solver, [ge(0, 5), le(1, 3)])
        set_bound(solver, le(0, 4), 1)
        assert propagate(solver) == CLAUSES_PROPAGATED
        assert solver.domains[1].tolist() == [0, 3]
        assert last_row(solver) == (le(1, 3), REASON_CLAUSE, clause)
        assert solver.clause_head[0] == solver.itrail_top[0]  # all the rows are visited
        assert solver.clause_used[clause] == 1  # a literal that the clause sets is a use

    def test_propagate_clauses_moves_a_watch_to_a_literal_that_is_not_false(self) -> None:
        solver = new_solver(3)
        clause, _ = add_clause(solver, [ge(0, 5), le(1, 3), ge(2, 1)])
        set_bound(solver, le(0, 4), 1)
        assert propagate(solver) == CLAUSES_PROPAGATED
        assert solver.domains.tolist() == [[0, 4], [0, 9], [0, 9]]  # nothing to set: two literals are free
        assert watched(solver, clause) == [ge(2, 1), le(1, 3)]
        assert watches_of(solver, le(0, 0)[0]) == []
        assert watches_of(solver, le(2, 0)[0]) == [clause << 1]
        assert solver.clause_used[clause] == 0  # a move is not a use

    def test_propagate_clauses_keeps_the_watch_of_a_clause_that_holds(self) -> None:
        # [x1 <= 3] is true: the clause holds, and the watch of the false [x0 >= 5] stays
        solver = new_solver(2)
        clause, _ = add_clause(solver, [ge(0, 5), le(1, 3)])
        set_bound(solver, le(1, 2), 1)
        set_bound(solver, le(0, 4), 1)
        assert propagate(solver) == CLAUSES_PROPAGATED
        assert solver.domains.tolist() == [[0, 4], [0, 2]]
        assert watches_of(solver, le(0, 0)[0]) == [clause << 1]

    def test_propagate_clauses_returns_the_clause_that_fails(self) -> None:
        solver = new_solver(2)
        clause, _ = add_clause(solver, [ge(0, 5), le(1, 3)])
        set_bound(solver, ge(1, 4), 1)
        set_bound(solver, le(0, 4), 1)
        assert propagate(solver) == clause
        assert solver.clause_used[clause] == 1  # a failure is a use

    def test_propagate_clauses_stops_when_the_implication_trail_is_full_and_continues(self) -> None:
        # the reserve takes the last free row: the propagation stops at the row that it visits, and visits it again
        solver = new_solver(2)
        add_clause(solver, [ge(0, 5), le(1, 3)])
        set_bound(solver, le(0, 4), 1)
        head = solver.clause_head[0]
        reserve = len(solver.itrail) - solver.itrail_top[0]
        assert propagate(solver, reserve) == CLAUSES_ITRAIL_FULL
        assert solver.clause_head[0] == head
        assert solver.domains[1].tolist() == [0, 9]
        assert propagate(solver) == CLAUSES_PROPAGATED
        assert solver.domains[1].tolist() == [0, 3]

    def test_reduce_clause_store_deletes_half_of_the_clauses_with_the_highest_lbd(self) -> None:
        solver = new_solver(6)
        clauses = [
            ([ge(0, 5), le(1, 3)], 5),
            ([ge(1, 5), le(2, 3)], 2),  # glue with no mark: a candidate, the last one
            ([ge(2, 5), le(3, 3), ge(4, 1)], 7),
            ([ge(3, 5), le(4, 3)], 4),
            ([ge(4, 5), le(5, 3)], 7),  # locked by the row below: kept
            ([ge(5, 5), le(0, 3)], 3),
        ]
        for literals, lbd in clauses:
            add_clause(solver, literals, lbd)
        set_bound(solver, le(5, 3), 1, REASON_CLAUSE, 4)
        # none has a mark: the candidates are the clauses 0, 1, 2, 3 and 5, and the two with the highest LBD go
        deleted_nb = reduce_clause_store(
            solver.clause_lits,
            solver.clause_start,
            solver.clause_lbd,
            solver.clause_used,
            solver.bound_head,
            solver.nodes,
            solver.bound_start,
            solver.watches,
            solver.store_top,
            solver.itrail,
            int(solver.itrail_top[0]),
        )
        assert deleted_nb == 2
        kept = [clauses[clause] for clause in (1, 3, 4, 5)]
        assert solver.store_top[STORE_CLAUSE_NB] == 4
        assert solver.store_top[STORE_LIT_NB] == 8
        for clause, (literals, lbd) in enumerate(kept):
            start, end = solver.clause_start[clause], solver.clause_start[clause + 1]
            assert [(lit[LIT_VAR_SIDE], lit[LIT_VALUE]) for lit in solver.clause_lits[start:end].tolist()] == literals
            assert solver.clause_lbd[clause] == lbd
        assert last_row(solver) == (le(5, 3), REASON_CLAUSE, 2)  # the new number of the locked clause
        # two watches for each clause, on its first two literals, and no other watch
        all_watches = []
        for clause in range(4):
            for slot, (var_side, _) in enumerate(watched(solver, clause)):
                assert (clause << 1) | slot in watches_of(solver, var_side ^ 1)
        for bound in range(12):
            all_watches += watches_of(solver, bound)
        assert sorted(all_watches) == list(range(8))
        check_nodes(solver)

    @pytest.mark.parametrize(
        "lbds,marked,expected_kept",
        [
            # the glue clause with no mark goes before the clauses with a mark, whatever their LBD
            ([2, 2, 5, 6], [0, 2, 3], [0, 2, 3]),
            # with no mark, the highest LBD first; the marked glue clause 0 is kept
            ([2, 2, 5, 6, 3, 4], [0], [0, 1, 4, 5]),
            # a nogood of the decisions (LBD 0) stays with no mark, although the clauses with no mark go first
            ([0, 3, 4], [1, 2], [0, 1]),
        ],
    )
    def test_reduce_clause_store_by_use(self, lbds: list[int], marked: list[int], expected_kept: list[int]) -> None:
        # design/lcg.md 6.4, "By use"; clause i has its own two bounds, so the kept clauses are found again
        solver = new_solver(len(lbds) + 1)
        for clause, lbd in enumerate(lbds):
            add_clause(solver, [ge(clause, 5), le(clause + 1, 3)], lbd)
        for clause in marked:
            solver.clause_used[clause] = 1
        deleted_nb = reduce_clause_store(
            solver.clause_lits,
            solver.clause_start,
            solver.clause_lbd,
            solver.clause_used,
            solver.bound_head,
            solver.nodes,
            solver.bound_start,
            solver.watches,
            solver.store_top,
            solver.itrail,
            int(solver.itrail_top[0]),
        )
        assert deleted_nb == len(lbds) - len(expected_kept)
        kept = [watched(solver, clause)[0][0] >> 1 for clause in range(int(solver.store_top[STORE_CLAUSE_NB]))]
        assert kept == expected_kept
        assert solver.clause_used[: len(kept)].tolist() == [0] * len(kept)  # each kept clause starts a new window
        check_nodes(solver)

    def test_reduce_clause_store_deletes_the_oldest_clause_among_equal_lbds(self) -> None:
        solver = new_solver(4)
        for clause in range(4):
            add_clause(solver, [ge(clause, 5), le((clause + 1) % 4, 3)], 6)
        reduce_clause_store(
            solver.clause_lits,
            solver.clause_start,
            solver.clause_lbd,
            solver.clause_used,
            solver.bound_head,
            solver.nodes,
            solver.bound_start,
            solver.watches,
            solver.store_top,
            solver.itrail,
            int(solver.itrail_top[0]),
        )
        assert [watched(solver, clause)[0] for clause in range(2)] == [ge(2, 5), ge(3, 5)]

    @pytest.mark.parametrize("seed", range(6))
    def test_propagate_clauses_against_brute_force(self, seed: int) -> None:
        # random clauses, then random descents with backtracks and reductions: after each propagation, the domains are
        # the fixpoint of the clauses, a false watch has a true partner, the nodes are sorted with each watch once, and
        # each row keeps its last false node (design/lcg.md, 4.8)
        rng = random.Random(20261209 + seed)
        variable_nb = 4
        solver = new_solver(variable_nb)
        for _ in range(16):
            bounds = rng.sample(range(variable_nb << 1), rng.choice((2, 3)))
            add_clause(solver, [(bound, rng.randint(1, 8)) for bound in bounds], rng.randint(1, 6))
        assert propagate(solver) == CLAUSES_PROPAGATED
        saved = [(int(solver.itrail_top[0]), solver.state.copy())]
        for step in range(40):
            free = [
                variable for variable in range(variable_nb) if solver.domains[variable, 0] < solver.domains[variable, 1]
            ]
            if not free or (len(saved) > 1 and rng.random() < 0.25):
                backtrack(solver, saved)
                continue
            variable = rng.choice(free)
            low, high = solver.domains[variable].tolist()
            side = rng.randint(0, 1)
            value = rng.randint(low + 1, high) if side == DOMAIN_MIN else rng.randint(low, high - 1)
            saved.append((int(solver.itrail_top[0]), solver.state.copy()))
            set_bound(solver, ((variable << 1) | side, value), len(saved) - 1)
            expected = clause_fixpoint(solver)
            status = propagate(solver)
            assert (status >= 0) == (expected is None), f"step {step}: status {status}"
            if status >= 0:
                backtrack(solver, saved)
                continue
            assert solver.domains.tolist() == expected, f"step {step}"
            check_watches(solver)
            check_nodes(solver)
            check_row_nodes(solver)
            if step % 7 == 6:
                reduce_clause_store(
                    solver.clause_lits,
                    solver.clause_start,
                    solver.clause_lbd,
                    solver.clause_used,
                    solver.bound_head,
                    solver.nodes,
                    solver.bound_start,
                    solver.watches,
                    solver.store_top,
                    solver.itrail,
                    int(solver.itrail_top[0]),
                )
                check_watches(solver)
                check_nodes(solver)
                check_row_nodes(solver)

    def test_backjump_moves_the_clause_head_down(self) -> None:
        # the rows that a backjump writes are new: the clause propagation must visit them, so its head goes down
        solver = LcgSolver(QueensProblem(4), log_level=LOG_LEVEL_ERROR)
        assert solver._run_search_loop() == SOLVER_SOLUTION  # with the choice points that led to it
        assert solver.clause_head[0] == solver.itrail_top[0]
        assert solver._backtrack()
        solver.interrupt()  # the loop stops after the analysis of the nogood of the solution, before it propagates
        assert solver._run_search_loop() == SOLVER_INTERRUPTED
        assert solver.clause_head[0] < solver.itrail_top[0]  # the row of the asserted literal

    def test_reset_to_root_applies_the_unit_clauses(self) -> None:
        # design/lcg.md 4.7: a restart must not forget the unit clauses
        solver = new_solver(2)
        store_unit(solver.unit_lits, solver.store_top, *le(1, 3))
        solver._reset_to_root()
        assert solver.domains.tolist() == [[0, 9], [0, 3]]
        assert last_row(solver) == (le(1, 3), REASON_ROOT, -1)
        assert solver.root_failed[0] == 0

    def test_reset_to_root_finds_a_unit_clause_that_is_false_at_the_root(self) -> None:
        solver = new_solver(1)
        store_unit(solver.unit_lits, solver.store_top, *ge(0, 10))
        solver._reset_to_root()
        assert solver.root_failed[0] == 1
        assert solver._run_search_loop() == SOLVER_NO_SOLUTION

    def test_a_clause_that_the_propagation_makes_false_is_a_clause_conflict(self) -> None:
        # with x0 = 1, one call of 2 x0 - x1 - x2 <= 0 makes both literals of the clause false together: the clause
        # fails in lcg_algorithm. The debug mode checks the explanation of each propagator failure, so a clause conflict
        # reported as a failure of propagator 0 stops the search
        problem = Problem([(0, 1)] * 3)
        problem.add_propagator(ALG_LINEAR_LEQ_C, [0, 1, 2], [2, -1, -1, 0])
        solver = LcgSolverWithClause(problem, debug=True, log_level=LOG_LEVEL_ERROR)
        solutions = sorted(tuple(solution.tolist()) for solution in solver.find_all())
        assert solutions == [(0, 0, 0), (0, 0, 1), (0, 1, 0)]
        # the clause fails at the root once the search has learned [x0 >= 1]: the empty clause ends the search
        assert solver.learned_clauses()[-1] == ([], 0, -1, 3)

    def test_a_reduction_keeps_the_clauses_of_the_problem(self) -> None:
        # no propagator implies them: a search without one of them would find wrong solutions. The two added clauses are
        # the only ones that the reduction can delete, and it deletes half of them.
        clauses = [[ge(x, 5), le(x + 1, 3)] for x in range(4)]
        solver = LcgSolver(Problem([(0, 9)] * 5), log_level=LOG_LEVEL_ERROR, clauses=clauses)
        solver._start_search()
        solver._reset_to_root()
        for x in range(2):
            add_clause(solver, [ge(x, 7), le(x + 1, 1)], lbd=5)
        solver._reduce_clause_store()
        assert solver.lcg_statistics[STATS_LCG_IDX_DELETED_CLAUSE_NB] == 1
        assert [watched(solver, clause) for clause in range(4)] == clauses
        check_watches(solver)

    def test_a_new_search_empties_the_store(self) -> None:
        # the clauses of an enumeration remove the solutions that it found: the next search must not keep them
        problem = AllIntervalSeriesProblem(7, True)
        solutions = [solution.tolist() for solution in BacktrackSolver(problem).find_all()]
        solver = LcgSolver(problem, log_level=LOG_LEVEL_ERROR)
        first = [solution.tolist() for solution in solver.find_all()]
        assert solver.store_top[STORE_CLAUSE_NB] + solver.store_top[STORE_UNIT_NB] > 0  # the case must learn
        first_choice_nb = solver.statistics[STATS_IDX_SOLVER_CHOICE_NB]
        second = [solution.tolist() for solution in solver.find_all()]
        assert first == second == solutions
        assert solver.statistics[STATS_IDX_SOLVER_CHOICE_NB] == 2 * first_choice_nb
        assert solver.statistics[STATS_IDX_SOLUTION_NB] == 2 * len(solutions)


class LcgSolverWithClause(LcgSolver):
    # a new search empties the store: the clause [x1 <= 0] or [x2 <= 0] is added after that
    def _start_search(self) -> None:
        super()._start_search()
        add_clause(self, [le(1, 0), le(2, 0)])


def new_solver(variable_nb: int) -> LcgSolver:
    # variables in [0, 9] and no propagator: only the clauses of the test change the domains
    return LcgSolver(Problem([(0, 9)] * variable_nb), log_level=LOG_LEVEL_ERROR)


def set_bound(
    solver: LcgSolver,
    literal: tuple[int, int],
    choicepoint: int,
    reason_kind: int = REASON_DECISION,
    reason_data: int = -1,
) -> None:
    var_side, value = literal
    solver.state[var_side] = value
    solver.itrail_top[0] = itrail_push(
        solver.itrail,
        solver.itrail_last,
        solver.itrail_top[0],
        var_side,
        value,
        choicepoint,
        reason_kind,
        reason_data,
        -1,
        -1,
    )


def add_clause(solver: LcgSolver, literals: list[tuple[int, int]], lbd: int = 3) -> tuple[int, bool]:
    clause = store_clause(
        solver.clause_lits,
        solver.clause_start,
        solver.clause_lbd,
        solver.clause_used,
        solver.store_top,
        np.array(literals, dtype=np.int32),
        len(literals),
        lbd,
    )
    attached = attach_clause(
        clause,
        solver.clause_lits,
        solver.clause_start,
        solver.bound_head,
        solver.nodes,
        solver.bound_start,
        solver.watches,
        solver.store_top,
        solver.state,
        solver.utrail_log,
        solver.utrail_top,
        solver.utrail_indices,
        0,
        solver.itrail,
        solver.itrail_top,
        solver.itrail_last,
        solver.clause_head,
        solver.choicepoint_top[0],
        solver.triggered_propagators,
        solver.entailed,
        solver.problem.triggers,
        solver.problem.triggers_offsets,
        solver.problem.propagator_infos,
    )
    return clause, attached


def propagate(solver: LcgSolver, itrail_reserve: int = 0) -> int:
    status, utrail_sz, itrail_sz = propagate_clauses(
        solver.state,
        solver.utrail_log,
        solver.utrail_indices,
        0,
        solver.utrail_top[0],
        solver.itrail,
        solver.itrail_last,
        solver.itrail_top[0],
        itrail_reserve,
        1,
        solver.clause_head,
        solver.clause_lits,
        solver.clause_start,
        solver.clause_used,
        solver.bound_head,
        solver.nodes,
        solver.bound_start,
        solver.watches,
        solver.store_top,
        solver.triggered_propagators,
        solver.entailed,
        solver.problem.triggers,
        solver.problem.triggers_offsets,
        solver.problem.propagator_infos,
    )
    solver.utrail_top[0] = utrail_sz
    solver.itrail_top[0] = itrail_sz
    return status


def watched(solver: LcgSolver, clause: int) -> list[tuple[int, int]]:
    start = solver.clause_start[clause]
    return [(lit[LIT_VAR_SIDE], lit[LIT_VALUE]) for lit in solver.clause_lits[start : start + 2].tolist()]


def nodes_of(solver: LcgSolver, bound: int) -> list[int]:
    nodes: list[int] = []
    node = solver.bound_head[bound]
    while node >= 0:
        # a list that the store did not link again can have a cycle: stop with a failure, not a hang
        assert len(nodes) < solver.store_top[STORE_NODE_NB], f"the nodes of bound {bound} have a cycle"
        nodes.append(int(node))
        node = solver.nodes[node, NODE_NEXT]
    return nodes


def watches_of(solver: LcgSolver, bound: int) -> list[int]:
    watches: list[int] = []
    for node in nodes_of(solver, bound):
        watch = solver.nodes[node, NODE_WATCH]
        while watch >= 0:
            assert len(watches) < len(solver.watches), f"the watches of bound {bound} have a cycle"
            watches.append(int(watch))
            watch = solver.watches[watch]
    return watches


def check_nodes(solver: LcgSolver) -> None:
    # the nodes of each bound are in the increasing order of their keys, and each watch is in the node of its literal,
    # once
    seen: list[int] = []
    for bound in range(len(solver.bound_head)):
        keys = [int(solver.nodes[node, NODE_KEY]) for node in nodes_of(solver, bound)]
        assert keys == sorted(set(keys)), f"the keys of bound {bound} are not increasing: {keys}"
        for node in nodes_of(solver, bound):
            watch = solver.nodes[node, NODE_WATCH]
            while watch >= 0:
                lit = solver.clause_start[watch >> 1] + (watch & 1)
                var_side, value = solver.clause_lits[lit, :LIT_WIDTH].tolist()
                assert solver.clause_lits[lit, LIT_NODE] == node and var_side ^ 1 == bound
                assert solver.nodes[node, NODE_KEY] == bound_key(bound & 1, value)
                seen.append(int(watch))
                watch = solver.watches[watch]
    assert sorted(seen) == list(range(2 * solver.store_top[STORE_CLAUSE_NB]))


def backtrack(solver: LcgSolver, saved: list[tuple[int, np.ndarray]]) -> None:
    # back to the state before the last decision of the test, as a backjump of one level
    itrail_mark, state = saved.pop()
    itrail_pop(solver.itrail, solver.itrail_top, solver.itrail_last, itrail_mark)
    solver.state[:] = state
    solver.clause_head[0] = min(solver.clause_head[0], solver.itrail_top[0])


def clauses_of(solver: LcgSolver) -> list[list[tuple[int, int]]]:
    return [
        [
            (lit[LIT_VAR_SIDE], lit[LIT_VALUE])
            for lit in solver.clause_lits[solver.clause_start[clause] : solver.clause_start[clause + 1]].tolist()
        ]
        for clause in range(solver.store_top[STORE_CLAUSE_NB])
    ]


def is_true(domains: list[list[int]], literal: tuple[int, int]) -> bool:
    var_side, value = literal
    bounds = domains[var_side >> 1]
    return bounds[0] >= value if var_side & 1 == DOMAIN_MIN else bounds[1] <= value


def is_false(domains: list[list[int]], literal: tuple[int, int]) -> bool:
    var_side, value = literal
    bounds = domains[var_side >> 1]
    return bounds[1] < value if var_side & 1 == DOMAIN_MIN else bounds[0] > value


def clause_fixpoint(solver: LcgSolver) -> list[list[int]] | None:
    # unit propagation by brute force, from the domains before the propagation: None when a clause fails
    domains = solver.domains.tolist()
    changed = True
    while changed:
        changed = False
        for clause in clauses_of(solver):
            free = [literal for literal in clause if not is_false(domains, literal)]
            if not free:
                return None
            if len(free) == 1 and not is_true(domains, free[0]):
                var_side, value = free[0]
                domains[var_side >> 1][var_side & 1] = value
                changed = True
    return domains


def check_watches(solver: LcgSolver) -> None:
    # after a propagation, a false watched literal has a true partner: no clause can set a literal or fail
    domains = solver.domains.tolist()
    for clause in range(solver.store_top[STORE_CLAUSE_NB]):
        first, second = watched(solver, clause)
        if is_false(domains, first) or is_false(domains, second):
            assert is_true(domains, first) or is_true(domains, second), f"clause {clause}"


def check_row_nodes(solver: LcgSolver) -> None:
    # each row that the walk visited keeps the last node of its bound with a key lower than the key of its value
    for row in range(solver.clause_head[0]):
        bound, value = solver.itrail[row, ITRAIL_VAR_SIDE], solver.itrail[row, ITRAIL_VALUE]
        key = bound_key(bound & 1, value)
        false_nodes = [node for node in nodes_of(solver, bound) if solver.nodes[node, NODE_KEY] < key]
        assert solver.itrail[row, ITRAIL_NODE] == (false_nodes[-1] if false_nodes else -1), f"row {row}"


def last_row(solver: LcgSolver) -> tuple[tuple[int, int], int, int]:
    row = solver.itrail[solver.itrail_top[0] - 1]
    return (
        (int(row[ITRAIL_VAR_SIDE]), int(row[ITRAIL_VALUE])),
        int(row[ITRAIL_REASON_KIND]),
        int(row[ITRAIL_REASON_DATA]),
    )
