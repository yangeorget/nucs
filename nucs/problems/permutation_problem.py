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
from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_ALLDIFFERENT, ALG_INVERSE


class PermutationProblem(Problem):
    """
    A model for permutation.
    """

    def __init__(self, n: int):
        """
        Initializes the permutation problem.

        :param n: the number of variables/values
        :type n: int
        """
        self.n = n
        super().__init__([(0, n - 1)] * 2 * n)
        # the inverse implies the two alldifferents, which only add Hall pruning
        self.add_propagator(ALG_ALLDIFFERENT, range(n), redundant=True)
        self.add_propagator(ALG_ALLDIFFERENT, range(n, 2 * n), redundant=True)
        self.add_propagator(ALG_INVERSE, range(2 * n))
