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
import itertools
import random
from collections.abc import Callable

import pytest

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    LOG_LEVEL_ERROR,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.problems.problem import Problem
from nucs.propagators.connected_propagator import compute_domains_connected
from nucs.propagators.propagators import ALG_CONNECTED, ALG_TREE
from nucs.propagators.tree_propagator import compute_domains_tree
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver
from tests.propagators.propagator_test import PropagatorTest

# the number of nodes, the first ends of the edges, the second ends
PATH = [3, 0, 1, 1, 2]  # 0 - 1 - 2
TRIANGLE = [3, 0, 1, 0, 1, 2, 2]  # 0 - 1, 1 - 2, 0 - 2
SQUARE = [4, 0, 1, 2, 0, 1, 2, 3, 3]  # 0 - 1, 1 - 2, 2 - 3, 0 - 3
# a triangle 0, 1, 2 with the pendant node 3, and a loop on node 1
PENDANT = [4, 0, 1, 0, 2, 1, 1, 2, 2, 3, 1]
GRID = [6, 0, 1, 3, 4, 0, 1, 2, 1, 2, 4, 5, 3, 4, 5]  # two lines of three nodes
FREE = (0, 1)
SUBGRAPHS = [(compute_domains_connected, False), (compute_domains_tree, True)]


def is_subgraph(graph: list[int], point: tuple[int, ...], is_tree: bool) -> bool:
    """Tells whether the selected nodes and edges are connected, and make a tree when is_tree is set."""
    node_nb, edge_nb = graph[0], len(graph) // 2
    nodes = {node for node in range(node_nb) if point[node]}
    edges = [(graph[1 + e], graph[1 + edge_nb + e]) for e in range(edge_nb) if point[node_nb + e]]
    if not nodes or any(x not in nodes or y not in nodes for x, y in edges):
        return False
    reached = {min(nodes)}
    while more := {b for x, y in edges for a, b in ((x, y), (y, x)) if a in reached and b not in reached}:
        reached |= more
    return reached == nodes and (not is_tree or len(edges) == len(nodes) - 1)


class TestSubgraphs(PropagatorTest):
    @pytest.mark.parametrize(
        "compute_domains_fct,domains,parameters,consistency_result,expected_domains",
        [
            # the only path between two selected nodes
            (compute_domains_connected, [1, FREE, 1, FREE, FREE], PATH, PROP_ENTAILMENT, [[1, 1]] * 5),
            # a selected edge selects its ends, and an impossible node removes its edges
            (
                compute_domains_connected,
                [FREE, FREE, 0, 1, FREE],
                PATH,
                PROP_ENTAILMENT,
                [[1, 1], [1, 1], [0, 0], [1, 1], [0, 0]],
            ),
            # node 0 cannot reach the selected node 2
            (
                compute_domains_connected,
                [FREE, FREE, 1, 0, FREE],
                PATH,
                PROP_CONSISTENCY,
                [[0, 0], [0, 1], [1, 1], [0, 0], [0, 1]],
            ),
            # two selected nodes with no path
            (compute_domains_connected, [1, 0, 1, FREE, FREE], PATH, PROP_INCONSISTENCY, None),
            # the last possible node, then none
            (
                compute_domains_connected,
                [0, FREE, 0, FREE, FREE],
                PATH,
                PROP_ENTAILMENT,
                [[0, 0], [1, 1]] + [[0, 0]] * 3,
            ),
            (compute_domains_connected, [0, 0, 0, FREE, FREE], PATH, PROP_INCONSISTENCY, None),
            # nothing is selected and two nodes are possible
            (compute_domains_connected, [FREE] * 5, PATH, PROP_CONSISTENCY, [[0, 1]] * 5),
            # the last edge of a cycle: free for connected, whose constraint is then true, and impossible for tree
            (compute_domains_connected, [1, 1, 1, 1, 1, FREE], TRIANGLE, PROP_ENTAILMENT, [[1, 1]] * 5 + [[0, 1]]),
            (compute_domains_tree, [1, 1, 1, 1, 1, FREE], TRIANGLE, PROP_ENTAILMENT, [[1, 1]] * 5 + [[0, 0]]),
            (compute_domains_tree, [FREE] * 3 + [1] * 3, TRIANGLE, PROP_INCONSISTENCY, None),
            # each node is selected, but no edge is on all the paths
            (
                compute_domains_tree,
                [1, 1, 1, FREE, FREE, FREE],
                TRIANGLE,
                PROP_CONSISTENCY,
                [[1, 1]] * 3 + [[0, 1]] * 3,
            ),
            # a loop is a cycle, and one node is a tree
            (compute_domains_tree, [FREE, FREE], [1, 0, 0], PROP_ENTAILMENT, [[1, 1], [0, 0]]),
        ],
    )
    def test_compute_domains(
        self,
        compute_domains_fct: Callable,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_fct, domains, parameters, consistency_result, expected_domains)

    @pytest.mark.parametrize("compute_domains_fct,is_tree", SUBGRAPHS)
    def test_bounds_consistent_and_sound_against_brute_force(
        self, compute_domains_fct: Callable, is_tree: bool
    ) -> None:
        # one pass finds each impossible value, on random graphs with loops and parallel edges
        rng = random.Random(20261229)
        for _ in range(1500):
            node_nb = rng.randint(1, 5)
            graph = [node_nb] + [rng.randrange(node_nb) for _ in range(2 * rng.randint(0, 6))]
            bounds = [rng.choice([FREE, FREE, FREE, (0, 0), (1, 1)]) for _ in range(node_nb + len(graph) // 2)]

            def is_solution(point: tuple[int, ...], graph: list[int] = graph) -> bool:
                return is_subgraph(graph, point, is_tree)

            self.assert_bounds_consistent_against_brute_force(compute_domains_fct, bounds, graph, is_solution)
            self.assert_sound_against_brute_force(compute_domains_fct, bounds, graph, is_solution)

    @pytest.mark.parametrize("compute_domains_fct,is_tree", SUBGRAPHS)
    @pytest.mark.parametrize("graph", [TRIANGLE, SQUARE])
    def test_explanations_against_brute_force(
        self, compute_domains_fct: Callable, is_tree: bool, graph: list[int]
    ) -> None:
        self.assert_explanations_against_brute_force(
            compute_domains_fct,
            [FREE] * (graph[0] + len(graph) // 2),
            graph,
            lambda point: is_subgraph(graph, point, is_tree),
        )

    @pytest.mark.parametrize(
        "compute_domains_fct,domains,parameters,literal,expected_rows",
        [
            # the end of a selected edge, and an edge with an impossible end
            (compute_domains_connected, [FREE] * 3 + [1, FREE], PATH, (1, DOMAIN_MIN, 1), [(3, DOMAIN_MIN, 1)]),
            (compute_domains_connected, [0] + [FREE] * 4, PATH, (3, DOMAIN_MAX, 0), [(0, DOMAIN_MAX, 0)]),
            # node 1 separates two selected nodes: the graph without it needs no cut
            (
                compute_domains_connected,
                [1, FREE, 1, FREE, FREE],
                PATH,
                (1, DOMAIN_MIN, 1),
                [(0, DOMAIN_MIN, 1), (2, DOMAIN_MIN, 1)],
            ),
            # the edge 1 - 2 is the only one left between two selected nodes: node 3 is impossible
            (
                compute_domains_connected,
                [FREE, 1, 1, 0] + [FREE] * 4,
                SQUARE,
                (5, DOMAIN_MIN, 1),
                [(1, DOMAIN_MIN, 1), (2, DOMAIN_MIN, 1), (3, DOMAIN_MAX, 0)],
            ),
            # the selected edge 0 - 1 replaces the selected nodes. The part {2} has a cut of one edge, and the other
            # part one of the same size
            (
                compute_domains_connected,
                [FREE, FREE, FREE, 0, 1, 0, FREE, FREE],
                SQUARE,
                (2, DOMAIN_MAX, 0),
                [(4, DOMAIN_MIN, 1), (3, DOMAIN_MAX, 0), (5, DOMAIN_MAX, 0)],
            ),
            # two selected nodes with no path: the cut is around one of them
            (
                compute_domains_connected,
                [1, 0, 1, FREE, FREE],
                PATH,
                (-1, 0, 0),
                [(0, DOMAIN_MIN, 1), (2, DOMAIN_MIN, 1), (1, DOMAIN_MAX, 0)],
            ),
            # the part {4} has a border of one edge, and the part {0} one of two edges
            (
                compute_domains_connected,
                [FREE, 0, 0, 0, 1] + [FREE] * 5,
                [5, 0, 0, 1, 2, 3, 1, 2, 3, 3, 4],
                (0, DOMAIN_MAX, 0),
                [(4, DOMAIN_MIN, 1), (3, DOMAIN_MAX, 0)],
            ),
            # node 1 is at the end of two edges of the cut, and it is written once
            (
                compute_domains_connected,
                [1, 0, FREE] + [FREE] * 4,
                [3, 0, 0, 1, 1, 1, 1, 2, 2],
                (2, DOMAIN_MAX, 0),
                [(0, DOMAIN_MIN, 1), (1, DOMAIN_MAX, 0)],
            ),
            # no possible node, and the last one
            (
                compute_domains_tree,
                [0] * 3 + [FREE] * 2,
                PATH,
                (-1, 0, 0),
                [(node, DOMAIN_MAX, 0) for node in range(3)],
            ),
            (
                compute_domains_tree,
                [0, FREE, 0, FREE, FREE],
                PATH,
                (1, DOMAIN_MIN, 1),
                [(0, DOMAIN_MAX, 0), (2, DOMAIN_MAX, 0)],
            ),
            # a cycle: the edges of the path only, also with the other edges selected
            (
                compute_domains_tree,
                [FREE] * 4 + [1, 1, FREE, 1, FREE],
                PENDANT,
                (6, DOMAIN_MAX, 0),
                [(4, DOMAIN_MIN, 1), (5, DOMAIN_MIN, 1)],
            ),
            (
                compute_domains_tree,
                [FREE] * 4 + [1, 1, 1, 1, FREE],
                PENDANT,
                (-1, 0, 0),
                [(edge, DOMAIN_MIN, 1) for edge in (4, 5, 6)],
            ),
            # the constraint alone removes a loop
            (compute_domains_tree, [FREE] * 9, PENDANT, (8, DOMAIN_MAX, 0), []),
        ],
    )
    def test_explain(
        self,
        compute_domains_fct: Callable,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        literal: tuple[int, int, int],
        expected_rows: list[tuple[int, int, int]],
    ) -> None:
        bounds = [(domain, domain) if isinstance(domain, int) else domain for domain in domains]
        self.assert_explain(compute_domains_fct, bounds, parameters, literal, expected_rows)

    @pytest.mark.parametrize(
        "parameters,message",
        [
            # an end that is not a node
            ([2, 0, -1], "in 0..1, not -1"),
            ([2, 0, 2], "in 0..1, not 2"),
            # the second end is missing, one edge too many, more nodes than variables
            ([2, 0], "2 nodes and 1 ends do not agree"),
            ([2, 0, 0, 1, 1], "2 nodes and 4 ends do not agree"),
            ([4], "4 nodes and 0 ends do not agree"),
        ],
    )
    def test_a_wrong_graph_is_rejected(self, parameters: list[int], message: str) -> None:
        # the jitted code has no check of the indices: it would stop the process, or read the next propagator
        problem = Problem([FREE] * 3)
        problem.add_propagator(ALG_TREE, range(3), parameters)
        with pytest.raises(ValueError, match=message):
            BacktrackSolver(problem, log_level=LOG_LEVEL_ERROR)

    @pytest.mark.parametrize("algorithm,is_tree", [(ALG_CONNECTED, False), (ALG_TREE, True)])
    @pytest.mark.parametrize("solver_class,options", [(BacktrackSolver, {}), (LcgSolver, {"debug": True})])
    def test_solve_all(self, solver_class: type, options: dict[str, bool], algorithm: int, is_tree: bool) -> None:
        # the links of the graph stay in the state block, also after the backtracks
        variable_nb = GRID[0] + len(GRID) // 2
        problem = Problem([FREE] * variable_nb)
        problem.add_propagator(algorithm, range(variable_nb), GRID)
        solutions = [
            tuple(solution.tolist()) for solution in solver_class(problem, log_level=LOG_LEVEL_ERROR, **options).solve()
        ]
        expected = {p for p in itertools.product(range(2), repeat=variable_nb) if is_subgraph(GRID, p, is_tree)}
        assert len(solutions) == len(set(solutions))
        assert set(solutions) == expected
