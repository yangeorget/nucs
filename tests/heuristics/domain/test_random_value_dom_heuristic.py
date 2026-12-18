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
from nucs.heuristics.heuristics import DOM_HEURISTIC_RANDOM_VALUE
from nucs.problems.problem import Problem
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.searches import Search


class TestRandomValueDomHeuristic:
    def test_find_all(self) -> None:
        """
        A random order must not lose or repeat a solution.

        The order is not asserted: DECISION_EQ parks the values on the two sides of the draw, so the enumeration is
        still a partition.
        """
        problem = Problem([(1, 8)])
        solver = BacktrackSolver(problem, searches=[Search(dom_heuristic=DOM_HEURISTIC_RANDOM_VALUE)])
        solutions = solver.find_all()
        assert sorted(solution[0] for solution in solutions) == list(range(1, 9))

    def test_find_all_over_a_negative_domain(self) -> None:
        """
        A negative drawn value must reach the solver unchanged.

        random.randint gives an int64, so this heuristic is the one whose value is narrowed to SIGN_DOM_HEURISTIC; only
        a negative domain shows it.
        """
        problem = Problem([(-5, -1)])
        solver = BacktrackSolver(problem, searches=[Search(dom_heuristic=DOM_HEURISTIC_RANDOM_VALUE)])
        solutions = solver.find_all()
        assert sorted(solution[0] for solution in solutions) == list(range(-5, 0))

    def test_find_all_over_several_variables(self) -> None:
        problem = Problem([(0, 2), (0, 2)])
        solver = BacktrackSolver(problem, searches=[Search(dom_heuristic=DOM_HEURISTIC_RANDOM_VALUE)])
        solutions = solver.find_all()
        assert sorted(tuple(solution) for solution in solutions) == [(x, y) for x in range(3) for y in range(3)]
