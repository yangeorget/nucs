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
from nucs.constants import EVENT_MASK_GROUND, EVENT_MASK_MAX, EVENT_MASK_MIN, EVENT_MASK_NB, EVENT_NB
from nucs.problems.problem import INFO_ALGORITHM, INFO_COPIES, INFO_PRIORITY, Problem
from nucs.propagators.propagators import ALG_ALLDIFFERENT, ALG_LEQ_C, ALG_LINEAR_LEQ_C, ALG_NEQ, watchers
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver


class TestProblem:
    def test_init_triggers_watchers(self) -> None:
        problem = Problem([(0, 3)] * 4)
        problem.add_propagator(ALG_NEQ, [2, 0])
        problem.add_propagator(ALG_ALLDIFFERENT, [1, 2, 1])  # lists x1 twice
        problem.add_propagator(ALG_LINEAR_LEQ_C, [3, 2], [0, 1, 3])  # 0 * x3 + x2 <= 3: never wakes on x3
        problem.init()
        rows = []
        for variable in range(4):
            start, end = watchers(problem.triggers_offsets, variable)
            rows.append(problem.triggers[start:end].tolist())
        # each watcher once, in increasing order; x3 is watched by nothing
        assert rows == [[0], [1], [0, 1, 2], []]

    def test_init_triggers_events(self) -> None:
        problem = Problem([(0, 3)] * 3)
        problem.add_propagator(ALG_LEQ_C, [0, 1], [0])  # wakes on the min of x0 and on the max of x1
        problem.add_propagator(ALG_NEQ, [1, 2])  # wakes when a variable becomes ground
        problem.init()
        for variable, watched_masks in enumerate(
            ([EVENT_MASK_MIN], [EVENT_MASK_MAX, EVENT_MASK_GROUND], [0, EVENT_MASK_GROUND])
        ):
            for event_mask in range(EVENT_MASK_NB):
                slot = (variable << EVENT_NB) | event_mask
                start, end = problem.triggers_offsets[slot], problem.triggers_offsets[slot + 1]
                # a slice has each propagator that watches one of the events of its mask
                expected = [propagator for propagator, mask in enumerate(watched_masks) if mask & event_mask]
                assert problem.triggers[start:end].tolist() == expected, f"x{variable}, events {event_mask}"

    def test_init_propagator_infos(self) -> None:
        problem = Problem([(0, 3)] * 4)
        problem.add_propagator(ALG_NEQ, [2, 0])
        problem.add_propagator(ALG_ALLDIFFERENT, [1, 2, 1])  # lists x1 twice
        problem.add_propagator(ALG_LINEAR_LEQ_C, [3, 2], [0, 1, 3])
        problem.init()
        # one row for each propagator, and no closing row, unlike offsets
        assert problem.propagator_infos[:, INFO_ALGORITHM].tolist() == [ALG_NEQ, ALG_ALLDIFFERENT, ALG_LINEAR_LEQ_C]
        # neq has the smallest complexity, so it goes in the first bucket of the queue
        assert problem.propagator_infos[:, INFO_PRIORITY].tolist() == [0, 1, 1]
        # only alldifferent has a variable more than once
        assert problem.propagator_infos[:, INFO_COPIES].tolist() == [0, 1, 0]

    def test_init_twice_two_solvers_on_one_problem(self) -> None:
        # each solver initializes the problem again; a double count of the unbound variables made the second solver find
        # no solution
        problem = Problem([(0, 1), (0, 1)])
        problem.add_propagator(ALG_NEQ, [0, 1])
        assert len(BacktrackSolver(problem).find_all()) == 2
        assert problem.unbound_variable_nb == 2
        assert len(BacktrackSolver(problem).find_all()) == 2
        assert problem.unbound_variable_nb == 2

    def test_init_no_variable_one_empty_solution(self) -> None:
        # a FlatZinc model can have no variable when the compilation fixes them all; its one solution is empty
        assert [solution.tolist() for solution in BacktrackSolver(Problem([])).find_all()] == [[]]
