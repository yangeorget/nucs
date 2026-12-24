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
from collections.abc import Callable

import numpy as np
import pytest

from nucs.constants import LIVE_SET_MIN_ARITY, PROP_CONSISTENCY, PROP_INCONSISTENCY, STATE_REPORT
from nucs.propagators.count_eq_c_propagator import compute_domains_count_eq_c
from nucs.propagators.count_eq_propagator import compute_domains_count_eq
from nucs.propagators.count_geq_c_propagator import compute_domains_count_geq_c
from nucs.propagators.count_leq_c_propagator import compute_domains_count_leq_c
from nucs.propagators.counts import STATE_LIVE_SET_REPORT, get_state_count


class TestCounts:
    @pytest.mark.parametrize(
        "compute_domains_fct,has_counter",
        [
            (compute_domains_count_eq, True),
            (compute_domains_count_eq_c, False),
            (compute_domains_count_geq_c, False),
            (compute_domains_count_leq_c, False),
        ],
    )
    def test_live_set_filters_as_the_plain_scan(self, compute_domains_fct: Callable, has_counter: bool) -> None:
        # the case tables and the brute-force tests use few variables, so they check only the plain scan, and
        # assert_live_set_is_sound compares two live sets, so it does not see a rule that is wrong in the two
        rng = random.Random(20261224)
        for _ in range(300):
            n = rng.randint(LIVE_SET_MIN_ARITY, LIVE_SET_MIN_ARITY + 4)
            # with a = 1: fixed to a, without a, a is the min, a is the max, a is inside
            weights = [rng.randint(0, 3) for _ in range(4)] + [1]
            bounds = rng.choices([(1, 1), (0, 0), (1, 2), (0, 1), (0, 2)], weights, k=n)
            count_min = bounds.count((1, 1))
            count_max = n - bounds.count((0, 0))
            # near the two counts, where the rules apply
            c = max(0, rng.choice((count_min, count_max)) + rng.randint(-1, 1))
            parameters = np.array([1] if has_counter else [1, c], dtype=np.int32)
            if has_counter:
                bounds[-1] = (c, c + rng.randint(0, 2))
            label = f"{bounds} {parameters.tolist()}"
            plain_domains = np.array(bounds, dtype=np.int32)
            live_domains = plain_domains.copy()
            plain_state = np.ones(1, dtype=np.int32)  # the report cell only: no place for a live set
            live_state = np.zeros(sum(get_state_count(n, parameters.tolist())), dtype=np.int32)
            live_state[STATE_LIVE_SET_REPORT] = 1
            status = compute_domains_fct(plain_domains, parameters, plain_state)
            assert compute_domains_fct(live_domains, parameters, live_state) == status, label
            if status != PROP_INCONSISTENCY:
                assert live_domains.tolist() == plain_domains.tolist(), label
            if status == PROP_CONSISTENCY:
                assert live_state[STATE_LIVE_SET_REPORT] == plain_state[STATE_REPORT], label
