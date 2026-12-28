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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
from compare_solvers import (
    KIND_MAX,
    KIND_MIN,
    KIND_SAT,
    STATUS_ERROR,
    STATUS_OPT,
    STATUS_SAT,
    STATUS_UNKNOWN,
    STATUS_UNSAT,
    check_end,
)

CHOCO_CRASH = """Warning: The function/predicate `all_different_except_0' was deprecated in MiniZinc version 2.10.0.

Exception in thread "main" java.lang.UnsupportedOperationException: this type of literal is not supported
\tat org.chocosolver.solver.variables.impl.IntVarLazyLit.getLit(IntVarLazyLit.java:119)
\tat org.chocosolver.parser.flatzinc.ChocoFZN.main(ChocoFZN.java:25)
\t... 3 more
"""
CHOCO_ERROR = (
    'Exception in thread "main" java.lang.UnsupportedOperationException: this type of literal is not supported'
)
CHUFFED_WARNING = "WARNING: the --time-out flag has recently been changed.\n"


class TestCompareSolvers:
    # the cap is 120 s
    @pytest.mark.parametrize(
        "status, kind, rc, wall_s, stderr, expected_status, expected_note",
        [
            # the solver reaches the cap: a warning is not a failure
            (STATUS_UNKNOWN, KIND_MIN, 0, 120.0, CHUFFED_WARNING, STATUS_UNKNOWN, ""),
            (STATUS_SAT, KIND_MIN, 0, 120.0, CHUFFED_WARNING, STATUS_SAT, ""),
            # a complete run can stop before the cap
            (STATUS_OPT, KIND_MIN, 0, 0.5, CHUFFED_WARNING, STATUS_OPT, ""),
            (STATUS_UNSAT, KIND_MAX, 0, 0.5, "", STATUS_UNSAT, ""),
            (STATUS_SAT, KIND_SAT, 0, 0.5, "", STATUS_SAT, ""),
            # a crash of Choco: MiniZinc gives UNKNOWN and the exit code 0; the note has no line of the stack trace
            (
                STATUS_UNKNOWN,
                KIND_MIN,
                0,
                6.17,
                CHOCO_CRASH,
                STATUS_ERROR,
                f"stopped before the cap, last error line: {CHOCO_ERROR}",
            ),
            # CP-SAT rejects a mod whose divisor can be negative, with no message
            (STATUS_UNKNOWN, KIND_SAT, 0, 0.2, "", STATUS_ERROR, "stopped before the cap"),
            # a failure at the cap has only its exit code
            (STATUS_UNKNOWN, KIND_MIN, 1, 120.0, "", STATUS_ERROR, "exit code 1"),
            # a failure after a solution: the solution is valid, so the status does not change
            (
                STATUS_SAT,
                KIND_MAX,
                0,
                6.17,
                CHOCO_CRASH,
                STATUS_SAT,
                f"stopped before the cap with no proof, last error line: {CHOCO_ERROR}",
            ),
        ],
    )
    def test_check_end(
        self, status: str, kind: str, rc: int, wall_s: float, stderr: str, expected_status: str, expected_note: str
    ) -> None:
        assert check_end(status, kind, rc, wall_s, 120, stderr) == (expected_status, expected_note)
