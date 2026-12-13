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
import random

import numpy as np
import pytest
from numpy.typing import NDArray

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    EVENT_MASK_GROUND,
    EVENT_MASK_MAX,
    EVENT_MASK_MIN,
    EVENT_MASK_MIN_MAX,
    EVENT_MASK_NONE,
)
from nucs.solvers.choicepoints import CHOICEPOINT_ITRAIL_MARK, CHOICEPOINT_WIDTH
from nucs.solvers.lcg.implication_trail import (
    ITRAIL_CHOICEPOINT,
    ITRAIL_JUMP,
    ITRAIL_NODE,
    ITRAIL_PREV,
    ITRAIL_REASON_DATA,
    ITRAIL_REASON_KIND,
    ITRAIL_REASON_POS,
    ITRAIL_REASON_VAR_IDX,
    ITRAIL_SPAN,
    ITRAIL_VALID,
    ITRAIL_VALUE,
    ITRAIL_VAR_SIDE,
    ITRAIL_WIDTH,
    REASON_DECISION,
    REASON_PROPAGATOR,
    REASON_ROOT,
    allocate_itrail,
    itrail_check,
    itrail_pop,
    itrail_push,
    itrail_push_events,
    itrail_root,
    itrail_start,
)

INITIAL_DOMAINS = np.array([[0, 9], [0, 9]], dtype=np.int32)


class TestImplicationTrail:
    def test_itrail_push_and_itrail_pop_keep_the_chains(self) -> None:
        itrail, itrail_top, itrail_last = allocate_itrail(2)
        # two changes of the min of x0, with a change of the max of x1 between them
        itrail_sz = itrail_push(itrail, itrail_last, 0, 0, 2, 0, REASON_PROPAGATOR, 7, 0, 1)
        itrail_sz = itrail_push(itrail, itrail_last, itrail_sz, 3, 5, 1, REASON_DECISION, -1, -1, -1)
        itrail_sz = itrail_push(itrail, itrail_last, itrail_sz, 0, 4, 1, REASON_PROPAGATOR, 8, 2, 0)
        itrail_top[0] = itrail_sz
        # the push does not write ITRAIL_NODE: the walk of the clause propagation writes it
        assert itrail[:3, :ITRAIL_NODE].tolist() == [
            [0, 2, -1, 0, REASON_PROPAGATOR, 7, 0, 1],
            [3, 5, -1, 1, REASON_DECISION, -1, -1, -1],
            [0, 4, 0, 1, REASON_PROPAGATOR, 8, 2, 0],  # PREV is the first change of the min of x0
        ]
        assert itrail_last.tolist() == [2, -1, -1, 1]
        itrail_pop(itrail, itrail_top, itrail_last, 1)
        # the min of x0 is back at its first change, the max of x1 keeps its row
        assert itrail_top.tolist() == [1]
        assert itrail_last.tolist() == [0, -1, -1, -1]
        itrail_pop(itrail, itrail_top, itrail_last, 0)
        assert itrail_top.tolist() == [0]
        assert itrail_last.tolist() == [-1, -1, -1, -1]

    @pytest.mark.parametrize(
        "events,expected_rows",
        [
            (EVENT_MASK_NONE, []),
            (EVENT_MASK_MIN, [[2, 3]]),
            (EVENT_MASK_MAX, [[3, 6]]),
            (EVENT_MASK_MIN_MAX, [[2, 3], [3, 6]]),
            # the ground event adds no row: it is not a bound
            (EVENT_MASK_MIN_MAX | EVENT_MASK_GROUND, [[2, 3], [3, 6]]),
        ],
    )
    def test_itrail_push_events_adds_a_row_for_each_moved_bound(
        self, events: int, expected_rows: list[list[int]]
    ) -> None:
        itrail, _, itrail_last = allocate_itrail(2)
        state = np.array([0, 9, 3, 6, 2], dtype=np.int32)  # x1 is now [3, 6]
        itrail_sz = itrail_push_events(itrail, itrail_last, 0, state, 1, events, 2, REASON_PROPAGATOR, 5, 0, 3)
        assert itrail_sz == len(expected_rows)
        assert itrail[:itrail_sz, [ITRAIL_VAR_SIDE, ITRAIL_VALUE]].tolist() == expected_rows
        assert itrail[
            :itrail_sz,
            [ITRAIL_CHOICEPOINT, ITRAIL_REASON_KIND, ITRAIL_REASON_DATA, ITRAIL_REASON_POS, ITRAIL_REASON_VAR_IDX],
        ].tolist() == [[2, REASON_PROPAGATOR, 5, 0, 3]] * len(expected_rows)

    def test_itrail_root_records_the_bounds_not_at_their_initial_value(self) -> None:
        itrail, itrail_top, itrail_last = allocate_itrail(2)
        # what a previous search left, and the bound of the objective x1 at the root
        itrail_top[0] = 5
        itrail_last[:] = 4
        state = np.array([0, 9, 0, 6, 2], dtype=np.int32)
        itrail_root(state, INITIAL_DOMAINS, itrail, itrail_top, itrail_last)
        assert itrail_top.tolist() == [1]
        assert itrail[0, :ITRAIL_NODE].tolist() == [3, 6, -1, 0, REASON_ROOT, -1, -1, -1]
        assert itrail_last.tolist() == [-1, -1, -1, 0]
        choicepoints = np.zeros((4, CHOICEPOINT_WIDTH), dtype=np.int32)
        assert itrail_check(state, INITIAL_DOMAINS, itrail, itrail_top, itrail_last, choicepoints, 0) == ITRAIL_VALID

    def test_itrail_start_is_the_mark_of_the_previous_choicepoint(self) -> None:
        choicepoints = np.zeros((4, CHOICEPOINT_WIDTH), dtype=np.int32)
        choicepoints[:, CHOICEPOINT_ITRAIL_MARK] = [3, 5, 5, 8]  # a ternary split parked 1 and 2 at row 5
        assert [itrail_start(choicepoints, choicepoint) for choicepoint in range(4)] == [0, 3, 5, 5]

    def test_itrail_check_accepts_a_valid_trail(self) -> None:
        state, itrail, itrail_top, itrail_last, choicepoints = build_valid_trail()
        assert itrail_check(state, INITIAL_DOMAINS, itrail, itrail_top, itrail_last, choicepoints, 1) == ITRAIL_VALID

    @pytest.mark.parametrize(
        "row,column,value,expected",
        [
            (2, ITRAIL_VALUE, 2, 2),  # a row that does not tighten its bound
            (2, ITRAIL_PREV, -1, 2),  # a broken chain
            (1, ITRAIL_CHOICEPOINT, 0, 1),  # a row of choice point 0 after choice point 0 branched
            (2, ITRAIL_CHOICEPOINT, 2, 2),  # a choice point above the current one
            (2, ITRAIL_REASON_POS, 0, 2),  # a call that starts at an earlier choice point
            (2, ITRAIL_REASON_POS, 3, 2),  # a call that starts after its own row
            (2, ITRAIL_JUMP, -1, 2),  # a jump that does not follow the rule
            (2, ITRAIL_SPAN, 3, 2),  # a span that does not follow the rule
        ],
    )
    def test_itrail_check_finds_the_first_bad_row(self, row: int, column: int, value: int, expected: int) -> None:
        state, itrail, itrail_top, itrail_last, choicepoints = build_valid_trail()
        itrail[row, column] = value
        assert itrail_check(state, INITIAL_DOMAINS, itrail, itrail_top, itrail_last, choicepoints, 1) == expected

    @pytest.mark.parametrize("seed", range(3))
    def test_itrail_check_finds_a_bad_jump_on_long_chains(self, seed: int) -> None:
        # chains of many rows reach the case of the rule where a jump crosses two jumps: the replay accepts the jumps of
        # itrail_push, and finds the first row whose jump or span is changed
        rng = random.Random(20261211 + seed)
        choicepoints = np.zeros((1, CHOICEPOINT_WIDTH), dtype=np.int32)
        for itrail, itrail_top, itrail_last, initial_domains in random_trails(rng):
            state = np.zeros(5, dtype=np.int32)
            for var_side in range(4):
                last = itrail_last[var_side]
                state[var_side] = (
                    itrail[last, ITRAIL_VALUE] if last >= 0 else initial_domains[var_side >> 1, var_side & 1]
                )
            assert (
                itrail_check(state, initial_domains, itrail, itrail_top, itrail_last, choicepoints, 0) == ITRAIL_VALID
            )
            row = rng.randrange(int(itrail_top[0]))
            column = rng.choice((ITRAIL_JUMP, ITRAIL_SPAN))
            itrail[row, column] += 1
            assert itrail_check(state, initial_domains, itrail, itrail_top, itrail_last, choicepoints, 0) == row

    @pytest.mark.parametrize(
        "array,index,value,expected",
        [
            ("state", 3, 6, 3),  # the replay does not give the state: the number of rows
            ("itrail_last", 1, 0, 3),  # a chain that does not end at the row of itrail_last
            ("choicepoints", (0, CHOICEPOINT_ITRAIL_MARK), 0, 0),  # choice point 0 branched before its own row
            ("choicepoints", (0, CHOICEPOINT_ITRAIL_MARK), 2, 1),  # choice point 0 branched after a row of 1
        ],
    )
    def test_itrail_check_compares_with_the_state_and_the_marks(
        self, array: str, index: int | tuple[int, int], value: int, expected: int
    ) -> None:
        state, itrail, itrail_top, itrail_last, choicepoints = build_valid_trail()
        {"state": state, "itrail_last": itrail_last, "choicepoints": choicepoints}[array][index] = value
        assert itrail_check(state, INITIAL_DOMAINS, itrail, itrail_top, itrail_last, choicepoints, 1) == expected

    @pytest.mark.parametrize("seed", range(3))
    def test_the_jumps_cross_their_spans_along_pushes_and_pops(self, seed: int) -> None:
        # a jump of span k is the row k steps down the chain, and the spans follow the skew-binary rule: each search
        # is then O(log n) (design/proposals/lcg.md, 4.9). The pops reuse rows, whose jumps must be written again
        for itrail, itrail_top, itrail_last, _ in random_trails(random.Random(20261211 + seed)):
            for row in range(itrail_top[0]):
                below = row
                for _ in range(itrail[row, ITRAIL_SPAN]):
                    below = itrail[below, ITRAIL_PREV] if below >= 0 else -2
                assert itrail[row, ITRAIL_JUMP] == below, f"row {row}"
                jump = itrail[row, ITRAIL_JUMP]
                prev = itrail[row, ITRAIL_PREV]
                # the rule: a jump crosses the jump of the previous row and its own jump when their spans are equal
                if (
                    prev >= 0
                    and itrail[prev, ITRAIL_JUMP] >= 0
                    and itrail[prev, ITRAIL_SPAN] == itrail[itrail[prev, ITRAIL_JUMP], ITRAIL_SPAN]
                ):
                    assert jump == itrail[itrail[prev, ITRAIL_JUMP], ITRAIL_JUMP]
                else:
                    assert jump == prev

    @pytest.mark.parametrize(
        "domain_nb,row_nb",
        [
            (2, 1 << 16),  # a small problem gets the floor of the undo trail
            (3000, 32 * 3000),  # a wide problem gets 16 changes of each bound
        ],
    )
    def test_allocate_itrail(self, domain_nb: int, row_nb: int) -> None:
        itrail, itrail_top, itrail_last = allocate_itrail(domain_nb)
        assert itrail.shape == (row_nb, ITRAIL_WIDTH)
        assert itrail_top.tolist() == [0]
        assert itrail_last.tolist() == [-1] * (2 * domain_nb)


def random_trails(rng: random.Random) -> list[tuple[NDArray, NDArray, NDArray, NDArray]]:
    """
    Makes an implication trail of two variables in [0, 999] by six rounds of random pushes, each one a small step of a
    bound, with a random pop after each round, and returns a copy of it at the end of each round, before its pop: long
    chains, with rows that the pops make free and the next pushes write again.

    :param rng: the random generator
    :type rng: random.Random

    :return: for each copy, the implication trail, the number of rows in use, the last row of each bound and the initial
             domains
    :rtype: List[Tuple[NDArray, NDArray, NDArray, NDArray]]
    """
    initial_domains = np.array([[0, 999], [0, 999]], dtype=np.int32)
    itrail, itrail_top, itrail_last = allocate_itrail(2)
    trails = []
    for _ in range(6):
        for _ in range(rng.randint(50, 300)):
            var_side = rng.randrange(4)
            last = itrail_last[var_side]
            bound = itrail[last, ITRAIL_VALUE] if last >= 0 else initial_domains[var_side >> 1, var_side & 1]
            value = bound + rng.randint(1, 3) if var_side & 1 == DOMAIN_MIN else bound - rng.randint(1, 3)
            itrail_top[0] = itrail_push(
                itrail, itrail_last, itrail_top[0], var_side, value, 0, REASON_DECISION, -1, -1, -1
            )
        trails.append((itrail.copy(), itrail_top.copy(), itrail_last.copy(), initial_domains))
        itrail_pop(itrail, itrail_top, itrail_last, rng.randint(0, int(itrail_top[0])))
    return trails


def build_valid_trail() -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """
    Builds the implication trail of a path to choice point 1 on two variables in [0, 9]: at choice point 0, a
    propagator sets [x0 >= 2]; choice point 0 then branches on the decision [x1 <= 5]; at choice point 1, a propagator
    then sets [x0 >= 3].

    :return: the state, the implication trail, the number of rows in use, the last row of each bound and the stack of
             choice points
    :rtype: Tuple[NDArray, NDArray, NDArray, NDArray, NDArray]
    """
    itrail, itrail_top, itrail_last = allocate_itrail(2)
    choicepoints = np.zeros((4, CHOICEPOINT_WIDTH), dtype=np.int32)
    itrail_sz = itrail_push(itrail, itrail_last, 0, 0 << 1 | DOMAIN_MIN, 2, 0, REASON_PROPAGATOR, 0, 0, 0)
    choicepoints[0, CHOICEPOINT_ITRAIL_MARK] = itrail_sz
    itrail_sz = itrail_push(itrail, itrail_last, itrail_sz, 1 << 1 | DOMAIN_MAX, 5, 1, REASON_DECISION, -1, -1, -1)
    itrail_sz = itrail_push(itrail, itrail_last, itrail_sz, 0 << 1 | DOMAIN_MIN, 3, 1, REASON_PROPAGATOR, 1, 2, 0)
    itrail_top[0] = itrail_sz
    state = np.array([3, 9, 0, 5, 2], dtype=np.int32)
    return state, itrail, itrail_top, itrail_last, choicepoints
