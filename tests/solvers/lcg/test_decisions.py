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
import numpy as np
import pytest

from nucs.constants import (
    DECISION_EQ,
    DECISION_GT,
    DECISION_LE,
    DOMAIN_MAX,
    DOMAIN_MIN,
)
from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_LEQ_C
from nucs.solvers.buckets import STORAGE_OFFSET, buckets_empty
from nucs.solvers.choicepoints import (
    CHOICEPOINT_BOUND,
    CHOICEPOINT_ITRAIL_MARK,
    CHOICEPOINT_UTRAIL_MARK,
    CHOICEPOINT_VALUE,
    CHOICEPOINT_VARIABLE,
)
from nucs.solvers.lcg.decisions import (
    ASSUMPTIONS_DECIDED,
    ASSUMPTIONS_FALSE,
    ASSUMPTIONS_ROOM,
    ASSUMPTIONS_TRUE,
    PENDING_LIT_VALUE,
    PENDING_LIT_VAR_SIDE,
    decide,
    decide_assumptions,
    decision_literal,
    take_pending_lit,
)
from nucs.solvers.lcg.implication_trail import (
    ITRAIL_CHOICEPOINT,
    ITRAIL_REASON_DATA,
    ITRAIL_REASON_KIND,
    ITRAIL_VALUE,
    ITRAIL_VAR_SIDE,
    REASON_DECISION,
)
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.state import unbound_index

ASSUMPTION_DOMAINS = [(0, 5), (0, 5), (3, 3)]


class TestDecisions:
    @pytest.mark.parametrize(
        "kind,value,expected,expected_pending_lit",
        [
            (DECISION_LE, 3, (1 << 1 | DOMAIN_MAX, 3), [-1, -1]),  # [x1 <= 3]
            (DECISION_GT, 3, (1 << 1 | DOMAIN_MIN, 4), [-1, -1]),  # [x1 >= 4]
            (DECISION_EQ, 0, (1 << 1 | DOMAIN_MAX, 0), [-1, -1]),  # an EQ at the min is [x1 <= min]
            (DECISION_EQ, 9, (1 << 1 | DOMAIN_MIN, 9), [-1, -1]),  # an EQ at the max is [x1 >= max]
            (DECISION_EQ, 4, (1 << 1 | DOMAIN_MAX, 4), [1 << 1 | DOMAIN_MIN, 4]),  # an interior EQ: [x1 >= 4] waits
            (DECISION_EQ, -1, (1 << 1 | DOMAIN_MAX, 0), [-1, -1]),  # min_cost with no positive cost: clamped to the min
            (DECISION_EQ, 12, (1 << 1 | DOMAIN_MIN, 9), [-1, -1]),  # clamped to the max
        ],
    )
    def test_decision_literal(
        self, kind: int, value: int, expected: tuple[int, int], expected_pending_lit: list[int]
    ) -> None:
        pending_lit = np.full(2, -1, dtype=np.int32)
        assert decision_literal(0, 9, 1, kind, value, pending_lit) == expected
        assert pending_lit.tolist() == expected_pending_lit

    @pytest.mark.parametrize(
        "pending_var_side,x1_domain,expected",
        [
            (-1, (0, 4), (-1, 0)),  # no pending literal
            (1 << 1 | DOMAIN_MIN, (0, 4), (1 << 1 | DOMAIN_MIN, 4)),  # [x1 >= 4] is still open: a decision to make
            (1 << 1 | DOMAIN_MIN, (4, 4), (-1, 0)),  # the propagation of [x1 <= 4] fixed x1 to 4: [x1 >= 4] is true
            (1 << 1 | DOMAIN_MIN, (0, 3), (-1, 0)),  # the propagation lowered the max below 4: [x1 >= 4] is false
        ],
    )
    def test_take_pending_lit(
        self, pending_var_side: int, x1_domain: tuple[int, int], expected: tuple[int, int]
    ) -> None:
        state = np.array([0, 9, *x1_domain, 2], dtype=np.int32)
        pending_lit = np.array([pending_var_side, 4], dtype=np.int32)
        assert take_pending_lit(state, pending_lit) == expected
        assert pending_lit[PENDING_LIT_VAR_SIDE] == -1  # taken or dropped, it does not stay
        assert pending_lit[PENDING_LIT_VALUE] == 4

    @pytest.mark.parametrize(
        "side,value,expected_x1_domain,expected_unbound_nb,expected_triggered",
        [
            (DOMAIN_MAX, 4, [0, 4], 2, True),  # [x1 <= 4] moves the max, which x0 <= x1 watches
            (DOMAIN_MIN, 4, [4, 9], 2, False),  # [x1 >= 4] moves the min, which it does not watch
            (DOMAIN_MAX, 0, [0, 0], 1, True),  # a literal that grounds x1
        ],
    )
    def test_decide_applies_the_literal_and_records_the_marks(
        self,
        side: int,
        value: int,
        expected_x1_domain: list[int],
        expected_unbound_nb: int,
        expected_triggered: bool,
    ) -> None:
        problem = Problem([(0, 9), (0, 9)])
        problem.add_propagator(ALG_LEQ_C, [0, 1], [0])
        solver = LcgSolver(problem, log_level="ERROR")
        solver.choicepoints[:] = -1  # shows the cells that decide leaves
        self.decide(solver, 0 << 1 | DOMAIN_MAX, 8)  # a first decision, so that the marks are not 0
        buckets_empty(solver.triggered_propagators, problem.propagator_nb)
        utrail_sz, itrail_sz = int(solver.utrail_top[0]), int(solver.itrail_top[0])
        assert utrail_sz > 0 and itrail_sz > 0
        self.decide(solver, 1 << 1 | side, value)
        assert solver.domains.tolist() == [[0, 8], expected_x1_domain]
        assert solver.state[unbound_index(solver.state)] == expected_unbound_nb
        assert solver.triggered_propagators[STORAGE_OFFSET + problem.propagator_nb] == expected_triggered
        assert solver.choicepoint_top.tolist() == [2]
        # the row of the decision is on the new choice point
        rows = solver.itrail[itrail_sz : solver.itrail_top[0]]
        columns = [ITRAIL_VAR_SIDE, ITRAIL_VALUE, ITRAIL_CHOICEPOINT, ITRAIL_REASON_KIND, ITRAIL_REASON_DATA]
        assert rows[:, columns].tolist() == [[1 << 1 | side, value, 2, REASON_DECISION, -1]]
        # a backjump to choice point 1 restores to these marks; it parks no alternative
        assert solver.choicepoints[1, CHOICEPOINT_UTRAIL_MARK] == utrail_sz
        assert solver.choicepoints[1, CHOICEPOINT_ITRAIL_MARK] == itrail_sz
        parked = [CHOICEPOINT_VARIABLE, CHOICEPOINT_BOUND, CHOICEPOINT_VALUE]
        assert solver.choicepoints[1, parked].tolist() == [-1, -1, -1]
        # the choice point where the search works now
        assert solver.choicepoints[2, CHOICEPOINT_UTRAIL_MARK] == utrail_sz

    @pytest.mark.parametrize(
        "assumptions,expected_status,expected_domains,expected_rows",
        [
            # x0 and x1 get two rows each on choice point 1; x2 is already bound and gets none
            (
                [[0, 2], [1, 4], [2, 3]],
                ASSUMPTIONS_DECIDED,
                [[2, 2], [4, 4], [3, 3]],
                [[0, 2], [1, 2], [2, 4], [3, 4]],
            ),
            # all are true: no choice point
            ([[2, 3]], ASSUMPTIONS_TRUE, [[0, 5], [0, 5], [3, 3]], []),
            # a false assumption, after one that is not true: nothing is written
            ([[0, 2], [2, 4]], ASSUMPTIONS_FALSE, [[0, 5], [0, 5], [3, 3]], []),
        ],
    )
    def test_decide_assumptions(
        self,
        assumptions: list[list[int]],
        expected_status: int,
        expected_domains: list[list[int]],
        expected_rows: list[list[int]],
    ) -> None:
        problem = Problem(ASSUMPTION_DOMAINS)
        problem.add_propagator(ALG_LEQ_C, [0, 1], [0])
        solver = LcgSolver(problem, log_level="ERROR")
        itrail_sz = int(solver.itrail_top[0])
        buckets_empty(solver.triggered_propagators, problem.propagator_nb)
        status = self.decide_assumptions(solver, assumptions)
        assert status == expected_status
        assert solver.domains.tolist() == expected_domains
        decided = status == ASSUMPTIONS_DECIDED
        assert solver.choicepoint_top.tolist() == [1 if decided else 0]
        # the fixings put the propagator of x0 and x1 in the queue
        assert solver.triggered_propagators[STORAGE_OFFSET + problem.propagator_nb] == decided
        rows = solver.itrail[itrail_sz : solver.itrail_top[0]]
        assert rows[:, [ITRAIL_VAR_SIDE, ITRAIL_VALUE]].tolist() == expected_rows
        assert set(rows[:, ITRAIL_CHOICEPOINT].tolist()) <= {1}
        assert set(rows[:, ITRAIL_REASON_KIND].tolist()) <= {REASON_DECISION}
        if decided:
            # a backjump to level 0 restores to these marks
            assert solver.choicepoints[0, CHOICEPOINT_ITRAIL_MARK] == itrail_sz
            assert solver.choicepoints[1, CHOICEPOINT_UTRAIL_MARK] == solver.choicepoints[0, CHOICEPOINT_UTRAIL_MARK]

    def test_decide_assumptions_needs_room_for_their_rows(self) -> None:
        # two fixings need four rows and the two rows of the next step: with five rows, nothing is written
        solver = LcgSolver(Problem(ASSUMPTION_DOMAINS), log_level="ERROR")
        solver.itrail = solver.itrail[:5].copy()
        assert self.decide_assumptions(solver, [[0, 2], [1, 4]]) == ASSUMPTIONS_ROOM
        assert solver.domains.tolist() == [[0, 5], [0, 5], [3, 3]]
        assert solver.choicepoint_top.tolist() == [0]
        solver.itrail = np.zeros((6, solver.itrail.shape[1]), dtype=solver.itrail.dtype)
        assert self.decide_assumptions(solver, [[0, 2], [1, 4]]) == ASSUMPTIONS_DECIDED

    @staticmethod
    def decide(solver: LcgSolver, var_side: int, value: int) -> None:
        decide(
            solver.state,
            solver.utrail_log,
            solver.utrail_top,
            solver.utrail_indices,
            solver.choicepoints,
            solver.choicepoint_top,
            solver.itrail,
            solver.itrail_top,
            solver.itrail_last,
            solver.triggered_propagators,
            solver.entailed,
            solver.problem.triggers,
            solver.problem.triggers_offsets,
            solver.problem.propagator_infos,
            var_side,
            value,
        )

    @staticmethod
    def decide_assumptions(solver: LcgSolver, assumptions: list[list[int]]) -> int:
        return decide_assumptions(
            solver.state,
            solver.utrail_log,
            solver.utrail_top,
            solver.utrail_indices,
            solver.choicepoints,
            solver.choicepoint_top,
            solver.itrail,
            solver.itrail_top,
            solver.itrail_last,
            solver.triggered_propagators,
            solver.entailed,
            solver.problem.triggers,
            solver.problem.triggers_offsets,
            solver.problem.propagator_infos,
            np.array(assumptions, dtype=np.int32),
        )
