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
import sys
from pathlib import Path

import pytest

from tests.fzn.test_differential import IncompleteSearchError, ReferenceSolverError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
import differential_sweep
from differential_sweep import OUTCOME_ERROR, OUTCOME_FAILED, OUTCOME_PASSED, OUTCOME_SKIPPED, run_seed


class TestDifferentialSweep:
    # a NuCS search that stops at its time limit gives an answer that is not complete, but not wrong: before
    # IncompleteSearchError, seed 1380 (171,072 solutions) was a failure under the load of a sweep
    @pytest.mark.parametrize(
        "exception, outcome",
        [
            (None, OUTCOME_PASSED),
            (pytest.skip.Exception("the reference solvers disagree"), OUTCOME_SKIPPED),
            (AssertionError("nucs differs from org.gecode.gecode"), OUTCOME_FAILED),
            (IncompleteSearchError("NuCS on seed 0: the search did not end"), OUTCOME_ERROR),
            (ReferenceSolverError("a reference solver failed"), OUTCOME_ERROR),
        ],
    )
    def test_run_seed_outcome(
        self, monkeypatch: pytest.MonkeyPatch, exception: BaseException | None, outcome: str
    ) -> None:
        def check(seed: int, reference_solvers: list[str], offset_index_sets: bool) -> None:
            if exception is not None:
                raise exception

        monkeypatch.setattr(differential_sweep, "assert_agrees_with_the_references", check)
        assert run_seed(0, [], False)[1] == outcome
