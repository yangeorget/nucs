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
from itertools import pairwise

import pytest

from nucs.constants import EVENT_MASK_MAX, EVENT_MASK_MIN, EVENT_MASK_MIN_MAX, EVENT_MASK_NB, EVENT_NB
from nucs.problems.problem import (
    BUCKET_NB,
    INFO_ALGORITHM,
    INFO_COPIES,
    INFO_PRIORITY,
    OFFSETS_STATE,
    OFFSETS_STATE_HINT,
    Problem,
)
from nucs.propagators.propagators import (
    ALG_ALLDIFFERENT,
    ALG_ELEMENT_L_EQ_C,
    ALG_GCC,
    ALG_LEQ_C,
    ALG_LINEAR_LEQ_C,
    ALG_LINEAR_NEQ_C,
    ALG_MEMBER,
    ALG_NEQ,
    ALG_NVALUE,
    ALG_RELATION,
    watchers,
)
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
        problem.add_propagator(ALG_NEQ, [1, 2])  # wakes on each change of a bound, less those that its guards stop
        problem.init()
        for variable, watched_masks in enumerate(
            ([EVENT_MASK_MIN], [EVENT_MASK_MAX, EVENT_MASK_MIN_MAX], [0, EVENT_MASK_MIN_MAX])
        ):
            for event_mask in range(EVENT_MASK_NB):
                slot = (variable << EVENT_NB) | event_mask
                start, end = problem.triggers_offsets[slot], problem.triggers_offsets[slot + 1]
                # a slice has each propagator that watches one of the events of its mask
                expected = [propagator for propagator, mask in enumerate(watched_masks) if mask & event_mask]
                assert problem.triggers[start:end].tolist() == expected, f"x{variable}, events {event_mask}"

    def test_init_triggers_guards(self) -> None:
        problem = Problem([(0, 3)] * 3)
        problem.add_propagator(ALG_LEQ_C, [0, 1], [0])  # has no guard
        problem.add_propagator(ALG_LINEAR_NEQ_C, [2, 0], [1, 1, 3])  # one report cell, then two cells for each variable
        problem.add_propagator(ALG_LINEAR_NEQ_C, [1, 2, 1], [1, 1, 1, 3])  # x1 twice: its guards are not used
        problem.add_propagator(ALG_NEQ, [1, 2])
        problem.init()
        starts = problem.offsets[:, OFFSETS_STATE].tolist()
        assert [end - start for start, end in pairwise(starts)] == [0, 5, 7, 4]
        guards = {(1, 2): starts[1] + 1, (1, 0): starts[1] + 3, (3, 1): starts[3], (3, 2): starts[3] + 2}
        guards[2, 2] = starts[2] + 3
        half = len(problem.triggers) // 2
        assert half == problem.triggers_offsets[-1]
        for variable in range(3):
            for event_mask in range(EVENT_MASK_NB):
                slot = (variable << EVENT_NB) | event_mask
                for entry in range(problem.triggers_offsets[slot], problem.triggers_offsets[slot + 1]):
                    expected = guards.get((int(problem.triggers[entry]), variable), 0)
                    assert problem.triggers[half + entry] == expected, f"x{variable}, events {event_mask}"

    def test_init_triggers_local_guards(self) -> None:
        problem = Problem([(0, 3)] * 4)
        problem.add_propagator(ALG_NEQ, [3, 0])
        problem.add_propagator(ALG_ELEMENT_L_EQ_C, [0, 1, 2, 1, 3], [2])  # x1 twice: its guards are not used
        problem.init()
        neq, start, end = problem.offsets[:, OFFSETS_STATE].tolist()
        valid = problem.offsets[1, OFFSETS_STATE_HINT] - 1
        assert (valid, end - start) == (start, 7 + 2 * 5)
        entry_nb = problem.triggers_offsets[-1]
        assert len(problem.triggers) == 3 * entry_nb
        guards = {(0, 3): neq, (0, 0): neq + 2, (1, 1): 0}
        guards |= {(1, variable): 2 * (5 - var_idx) - end for var_idx, variable in ((0, 0), (2, 2), (4, 3))}
        for variable in range(4):
            slot = (variable << EVENT_NB) | EVENT_MASK_MIN_MAX
            for entry in range(problem.triggers_offsets[slot], problem.triggers_offsets[slot + 1]):
                propagator = int(problem.triggers[entry])
                # the index of a guard, negative when it is local; then the cell that tells if it is valid
                assert problem.triggers[entry_nb + entry] == guards.pop((propagator, variable))
                if propagator == 1:
                    assert problem.triggers[2 * entry_nb + entry] == valid
        assert not guards

    def test_init_propagator_infos(self) -> None:
        problem = Problem([(0, 3)] * 4)
        problem.add_propagator(ALG_NEQ, [2, 0])
        problem.add_propagator(ALG_ALLDIFFERENT, [1, 2, 1])  # lists x1 twice
        problem.add_propagator(ALG_LINEAR_LEQ_C, [3, 2], [0, 1, 3])
        problem.init()
        # one row for each propagator, and no closing row, unlike offsets
        assert problem.propagator_infos[:, INFO_ALGORITHM].tolist() == [ALG_NEQ, ALG_ALLDIFFERENT, ALG_LINEAR_LEQ_C]
        # neq has the smallest complexity, so it goes in the first bucket of the queue
        assert problem.propagator_infos[:, INFO_PRIORITY].tolist() == [0, 3, 1]
        # only alldifferent has a variable more than once
        assert problem.propagator_infos[:, INFO_COPIES].tolist() == [0, 1, 0]

    @pytest.mark.parametrize(
        "algorithm,variable_nb,parameters,priority",
        [
            (ALG_MEMBER, 1, list(range(0, 200, 2)), 0),
            (ALG_RELATION, 4, [0, 0, 0, 0, 1, 1, 1, 1] * 50, 1),
            (ALG_NVALUE, 31, [], 2),
            (ALG_ALLDIFFERENT, 4, [], 3),
            (ALG_ALLDIFFERENT, 31, [], 4),
        ],
    )
    def test_init_propagator_infos_measured_ranks(
        self, algorithm: int, variable_nb: int, parameters: list[int], priority: int
    ) -> None:
        # a large table and a large set run early, and alldifferent runs late: these ranks are measured, and they are not
        # the costs (design/propagators.md, "The queue")
        problem = Problem([(0, 200)] * variable_nb)
        problem.add_propagator(algorithm, range(variable_nb), parameters)
        problem.init()
        assert problem.propagator_infos[:, INFO_PRIORITY].tolist() == [priority]

    def test_init_propagator_infos_redundant_constraints_run_last(self) -> None:
        problem = Problem([(0, 1)] * 3)
        # each value 0 to 3 times: vacuous, so it is not posted and takes no index
        problem.add_propagator(ALG_GCC, [0, 1, 2], [0, 0, 0, 3, 3], redundant=True)
        problem.add_propagator(ALG_NEQ, [0, 1])
        problem.add_propagator(ALG_NEQ, [1, 2], redundant=True)
        for _ in range(2):  # each solver initializes the problem again
            problem.init()
            assert problem.propagator_infos[:, INFO_PRIORITY].tolist() == [0, BUCKET_NB - 1]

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
