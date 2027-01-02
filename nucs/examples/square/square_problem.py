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
from typing import Any

from numpy.typing import NDArray

from nucs.heuristics.heuristics import DOM_HEURISTIC_MIN_VALUE, VAR_HEURISTIC_SMALLEST_MINIMAL_VALUE
from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_CUMULATIVE_ENERGY, ALG_CUMULATIVE_GENERAL, ALG_DIFFN
from nucs.solvers.searches import Search


class SquarePlacementProblem(Problem):
    """
    The perfect square placement problem (CSPLIB #9, https://www.csplib.org/Problems/prob009/).

    Squares of given sizes are packed with no overlap into a ``width`` by ``height`` rectangle. One corner ``(x_i,
    y_i)`` per square; a diffn constraint keeps the squares disjoint, and two redundant cumulative constraints, one per
    axis, make the propagation strong. The cumulative propagators read the sizes as variables, so the problem has bound
    variables for the sizes, the height and the width, after the coordinates.
    """

    def __init__(self, width: int, height: int, sizes: list[int]) -> None:
        """
        Initializes the problem.

        :param width: the width of the master rectangle
        :type width: int
        :param height: the height of the master rectangle
        :type height: int
        :param sizes: the sizes of the squares to place
        :type sizes: List[int]
        """
        self.width = width
        self.height = height
        self.sizes = sorted(sizes, reverse=True)  # largest first: stronger propagation and a better symmetry break
        n = len(self.sizes)
        self.square_nb = n
        x_domains = [(0, width - s) for s in self.sizes]
        y_domains = [(0, height - s) for s in self.sizes]
        # symmetry breaking: the largest square is in the lower-left quadrant
        x_domains[0] = (0, (width - self.sizes[0]) // 2)
        y_domains[0] = (0, (height - self.sizes[0]) // 2)
        super().__init__(x_domains + y_domains)
        xs = list(range(n))
        ys = list(range(n, 2 * n))
        self.add_propagator(ALG_DIFFN, xs + ys, self.sizes + self.sizes)
        first_size = self.add_variables([*self.sizes, height, width])
        sizes = list(range(first_size, first_size + n))
        # at each column, the heights of the covering squares fit in the height; at each row, their widths in the width
        for starts, capacity in ((xs, first_size + n), (ys, first_size + n + 1)):
            variables = [*starts, *sizes, *sizes, capacity]
            self.add_propagator(ALG_CUMULATIVE_GENERAL, variables)
            self.add_propagator(ALG_CUMULATIVE_ENERGY, variables, redundant=True)

    def recommended_searches(self) -> list[Search]:
        """
        Returns the recommended search: the x coordinates first, then the y coordinates, each time the square that can
        go leftmost (or lowest) at that position (smallest min with min_value). Use ``BacktrackSolver(problem,
        searches=problem.recommended_searches())``.

        :return: a two-search sequential search, x coordinates then y coordinates
        :rtype: List[Search]
        """
        n = self.square_nb
        return [
            Search(range(n), VAR_HEURISTIC_SMALLEST_MINIMAL_VALUE, dom_heuristic=DOM_HEURISTIC_MIN_VALUE),
            Search(range(n, 2 * n), VAR_HEURISTIC_SMALLEST_MINIMAL_VALUE, dom_heuristic=DOM_HEURISTIC_MIN_VALUE),
        ]

    def x(self, square: int) -> int:
        """
        Returns the variable index of the x coordinate of a square's bottom-left corner.

        :param square: the square index
        :type square: int

        :return: the x-coordinate variable index
        :rtype: int
        """
        return square

    def y(self, square: int) -> int:
        """
        Returns the variable index of the y coordinate of a square's bottom-left corner.

        :param square: the square index
        :type square: int

        :return: the y-coordinate variable index
        :rtype: int
        """
        return self.square_nb + square

    def solution_as_printable(self, solution: NDArray) -> Any:
        sol_as_printable = ""
        for i in range(self.square_nb):
            sol_as_printable += f"square {self.sizes[i]}: ({int(solution[self.x(i)])}, {int(solution[self.y(i)])})\n"
        return sol_as_printable
