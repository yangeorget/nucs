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
from pathlib import Path

import pytest
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY
from nucs.fzn.__main__ import build_arg_parser, main
from nucs.fzn.builtins import BUILTINS
from nucs.fzn.model import FznModel
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.propagators import get_complexity_linear, get_triggers_min_max, register_propagator
from nucs.solvers.restart_policies import RESTART_LUBY, RestartPolicy


class TestMain:
    def test_build_arg_parser_cli_parses_output_options(self) -> None:
        from nucs.fzn.__main__ import build_arg_parser

        args = build_arg_parser().parse_args(["model.fzn", "--output-mode", "json", "--output-objective"])
        assert args.output_mode == "json"
        assert args.output_objective is True

    def test_parse_args_cli_parses_time_limit(self) -> None:
        from nucs.fzn.__main__ import build_arg_parser

        assert build_arg_parser().parse_args(["model.fzn", "-t", "1500"]).time_limit == 1500
        assert build_arg_parser().parse_args(["model.fzn"]).time_limit is None

    def test_parse_args_cli_parses_intermediate_solutions(self) -> None:
        from nucs.fzn.__main__ import build_arg_parser

        assert build_arg_parser().parse_args(["model.fzn", "-i"]).intermediate_solutions is True
        assert build_arg_parser().parse_args(["model.fzn"]).intermediate_solutions is False

    def test_parse_args_cli_output_mode_defaults_to_item(self) -> None:
        from nucs.fzn.__main__ import build_arg_parser

        args = build_arg_parser().parse_args(["model.fzn"])
        assert args.output_mode == "item"
        assert args.output_objective is False

    def test_main_free_search_and_restart_flags(self) -> None:
        args = build_arg_parser().parse_args(["-f", "--restart", "luby,500", "model.fzn"])
        assert args.free_search
        assert args.restart == RestartPolicy(RESTART_LUBY, 500)
        with pytest.raises(SystemExit):  # a wrong policy is a usage error
            build_arg_parser().parse_args(["--restart", "fibonacci", "model.fzn"])

    @pytest.mark.parametrize("seed", ["-1", "4294967296", "9223372036854775808", "abc"])
    def test_main_a_seed_out_of_32_bits_is_a_usage_error(self, seed: str) -> None:
        # the generator of Numba takes the seed modulo 2^32: -r 7 and -r 4294967303 gave the same search
        assert build_arg_parser().parse_args(["-r", "4294967295", "model.fzn"]).random_seed == 4294967295
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(["-r", seed, "model.fzn"])

    def test_main_last_conflict_flag(self) -> None:
        assert build_arg_parser().parse_args(["--last-conflict", "model.fzn"]).last_conflict is True
        assert build_arg_parser().parse_args(["--no-last-conflict", "model.fzn"]).last_conflict is False
        assert build_arg_parser().parse_args(["model.fzn"]).last_conflict is None  # the mode's default

    def test_main_lcg_flag(self) -> None:
        assert build_arg_parser().parse_args(["--lcg", "model.fzn"]).lcg is True
        assert build_arg_parser().parse_args(["--no-lcg", "model.fzn"]).lcg is False
        assert build_arg_parser().parse_args(["model.fzn"]).lcg is None  # the mode's default

    @pytest.mark.parametrize("flags", [["--no-lcg"], ["--lcg"]])
    @pytest.mark.parametrize(
        "domain,expected",
        [
            ("1..1", ""),  # printed =====UNSATISFIABLE=====
            ("0..1", "x = 0;\n----------\n"),  # printed ========== after the solution
        ],
    )
    def test_main_an_exception_in_a_propagator_proves_nothing(
        self,
        domain: str,
        expected: str,
        flags: list[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        algorithm = register_propagator(get_triggers_min_max, get_complexity_linear, compute_domains_raising)

        def add_raising(model: FznModel, args: list) -> None:
            model.problem.add_propagator(algorithm, [model.var_index_of(args[0])])

        monkeypatch.setitem(BUILTINS, "raising", add_raising)
        # no signal handler in the process of the tests
        monkeypatch.setattr("nucs.fzn.runner._interrupt_on_sigterm", lambda solver: None)
        path = tmp_path / "model.fzn"
        path.write_text(f"var {domain}: x :: output_var;\nconstraint raising(x);\nsolve satisfy;\n")
        with pytest.raises(ValueError, match="raised by the test"):
            main(["-a", *flags, str(path)])
        assert capsys.readouterr().out == expected


@njit_no_refcount
def compute_domains_raising(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    if domains[0, DOMAIN_MIN] == domains[0, DOMAIN_MAX] == 1:
        raise ValueError("raised by the test")
    return PROP_CONSISTENCY
