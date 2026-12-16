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
import io
import os
import signal
import subprocess
import sys
import tempfile

import pytest

from nucs.fzn import runner
from nucs.fzn.model import FznModel, build_model
from nucs.fzn.parser import parse
from nucs.fzn.runner import run
from nucs.fzn.search_annotations import free_search_heuristics
from nucs.solvers.restart_policies import RESTART_LUBY, RestartPolicy
from nucs.solvers.searches import Search
from tests.fzn.fzn_test import solve_fzn


class TestRunner:
    @pytest.mark.parametrize("lcg", [False, True])
    def test_solve_fzn_minimize(self, lcg: bool) -> None:
        out = solve_fzn(
            "var 0..10: x :: output_var;\nvar 0..10: y :: output_var;\n"
            "constraint int_plus(x, y, 10);\nconstraint int_le(y, x);\n"
            "solve minimize x;",
            lcg=lcg,
        )
        assert "x = 5;" in out
        assert out.strip().endswith("==========")

    OPTIMIZATION_MODEL = (
        "var 0..9: x :: output_var;\nvar 0..18: z;\n"
        "constraint int_eq(x, z);\nconstraint int_le(z, 4);\nsolve maximize z;"
    )

    def test_solve_fzn_optimization_prints_only_the_optimum_by_default(self) -> None:
        # input_order/indomain_min finds z=0 first and branch-and-bound improves it up to the optimum 4, but
        # the FlatZinc interface asks for the intermediate solutions with -a / -i: without either, only the
        # optimal solution is printed, followed by the search-complete marker
        out = solve_fzn(self.OPTIMIZATION_MODEL, output_objective=True)
        objectives = [int(line.split("=")[1].strip(" ;")) for line in out.splitlines() if "_objective" in line]
        assert objectives == [4]
        assert out.rstrip().endswith("==========")  # optimality proven after the solution

    @pytest.mark.parametrize("all_solutions,intermediate", [(True, False), (False, True)])
    def test_solve_fzn_optimization_streams_improving_solutions_on_request(
        self, all_solutions: bool, intermediate: bool
    ) -> None:
        # both -a and -i ask for the intermediate solutions: every improving one is streamed, in
        # non-decreasing objective order, before the search-complete marker
        out = solve_fzn(
            self.OPTIMIZATION_MODEL,
            all_solutions=all_solutions,
            output_objective=True,
            intermediate_solutions=intermediate,
        )
        objectives = [int(line.split("=")[1].strip(" ;")) for line in out.splitlines() if "_objective" in line]
        assert len(objectives) > 1  # streamed, not just the optimum
        assert objectives == sorted(objectives)  # each solution improves on the previous
        assert objectives[-1] == 4  # the last streamed solution is the optimum
        assert out.rstrip().endswith("==========")

    def test_build_model_statistics_go_to_the_solution_stream(self) -> None:
        # the FlatZinc interface puts statistics on standard output as comments: on stderr, `minizinc -s`
        # never sees them
        out = io.StringIO()
        run(build_model(parse("var 0..2: x :: output_var;\nsolve satisfy;")), out, statistics=True)
        text = out.getvalue()
        assert "%%%mzn-stat: SOLUTION_NB=1" in text
        assert text.rstrip().endswith("%%%mzn-stat-end")  # the block concludes the stream
        assert text.index("----------") < text.index("%%%mzn-stat:")  # after the solutions, not before

    def test_solve_fzn_a_time_limit_streams_so_the_incumbent_survives(self) -> None:
        # MiniZinc may end the run from outside before the solver's own deadline stops it, so under a time
        # limit the best solution found so far has to be on the stream already, or the kill loses it. A
        # generous limit still proves optimality here; what matters is that the improving solutions were
        # printed on the way.
        out = solve_fzn(self.OPTIMIZATION_MODEL, output_objective=True, time_limit_ms=600_000)
        objectives = [int(line.split("=")[1].strip(" ;")) for line in out.splitlines() if "_objective" in line]
        assert len(objectives) > 1
        assert objectives[-1] == 4

    def test_solve_fzn_time_limit_reports_unknown_when_nothing_is_found(self) -> None:
        # a deadline already in the past stops the satisfy search before its first solution: nothing was
        # found but the space was not exhausted, which is exactly what the unknown marker reports
        out = solve_fzn("var 0..9: x :: output_var;\nsolve satisfy;", time_limit_ms=0)
        assert out.strip() in ("=====UNKNOWN=====", "x = 0;\n----------")

    @pytest.mark.skipif(sys.platform == "win32", reason="MiniZinc sends SIGTERM on POSIX only")
    def test_fzn_nucs_prints_its_statistics_on_sigterm(self) -> None:
        # MiniZinc enforces its time limit with SIGTERM, then SIGKILL a second later. The first solution
        # comes at once, but proving that 13 pigeons do not fit in 12 holes does not end, so the signal
        # lands inside the compiled search: the run must still conclude its stream with the statistics.
        xs = [f"x{i}" for i in range(13)]
        lines = [f"var 0..12: {x} :: output_var;" for x in xs] + ["var 0..12: m :: output_var;"]
        lines += [f"constraint int_ne({x}, {y});" for i, x in enumerate(xs) for y in xs[i + 1 :]]
        lines += [f"constraint int_le({x}, m);" for x in xs]
        lines.append(f"solve :: int_search([{', '.join(xs)}], input_order, indomain_min, complete) minimize m;")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pigeons.fzn")
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            process = subprocess.Popen(
                [sys.executable, "-m", "nucs.fzn", "-a", "-s", path], stdout=subprocess.PIPE, text=True
            )
            try:
                assert process.stdout is not None
                # the first solution proves the handler is installed, since it is installed before the search
                while (line := process.stdout.readline()) != "----------\n":
                    assert line, "fzn-nucs exited before its first solution"
                process.send_signal(signal.SIGTERM)
                rest, _ = process.communicate(timeout=60)
            finally:
                process.kill()
        assert process.returncode == 0
        assert "==========" not in rest  # interrupted, so no optimality claim
        assert rest.rstrip().endswith("%%%mzn-stat-end")
        assert "%%%mzn-stat: SOLUTION_NB=1" in rest

    def test_fzn_nucs_time_limit_stops_the_compiled_search(self) -> None:
        # run without MiniZinc, nothing but -t stops a proof that 13 pigeons do not fit in 12 holes: the
        # limit has to stop the compiled search itself, and the run still concludes its stream
        xs = [f"x{i}" for i in range(13)]
        lines = [f"var 0..11: {x} :: output_var;" for x in xs]
        lines += [f"constraint int_ne({x}, {y});" for i, x in enumerate(xs) for y in xs[i + 1 :]]
        lines.append(f"solve :: int_search([{', '.join(xs)}], input_order, indomain_min, complete) satisfy;")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pigeons.fzn")
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            process = subprocess.run(
                [sys.executable, "-m", "nucs.fzn", "-s", "-t", "200", path],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        assert process.returncode == 0
        assert "=====UNKNOWN=====" in process.stdout
        assert "=====UNSATISFIABLE=====" not in process.stdout
        assert process.stdout.rstrip().endswith("%%%mzn-stat-end")

    @pytest.mark.parametrize("last_conflict", [False, True])
    def test_run_restarts_and_last_conflict(self, last_conflict: bool) -> None:
        # 4 pigeons in 3 holes behind a restart annotation: the proof must still end, with or without last-conflict
        text = (
            "array [1..4] of var 0..2: x;\n"
            + "".join(f"constraint int_ne(x[{i}], x[{j}]);\n" for i in range(1, 5) for j in range(i + 1, 5))
            + "solve :: restart_luby(1) :: int_search(x, dom_w_deg, indomain_min, complete) satisfy;\n"
        )
        out = io.StringIO()
        run(build_model(parse(text)), out, statistics=True, last_conflict=last_conflict)
        assert "=====UNSATISFIABLE=====" in out.getvalue()
        assert "SOLVER_RESTART_NB=0" not in out.getvalue()

    def test_run_lcg_learns_and_prints_the_statistics_of_the_learning(self) -> None:
        # 4 pigeons in 3 holes: each failure of the proof is a conflict, and the statistics tell it
        text = (
            "array [1..4] of var 0..2: x;\n"
            + "".join(f"constraint int_ne(x[{i}], x[{j}]);\n" for i in range(1, 5) for j in range(i + 1, 5))
            + "solve satisfy;\n"
        )
        out = io.StringIO()
        run(build_model(parse(text)), out, statistics=True, lcg=True)
        assert "=====UNSATISFIABLE=====" in out.getvalue()
        assert "%%%mzn-stat: LCG_CONFLICT_NB=" in out.getvalue()
        assert "%%%mzn-stat: LCG_CONFLICT_NB=0\n" not in out.getvalue()

    @pytest.mark.parametrize("lcg,failures", [(False, "PROPAGATOR_INCONSISTENCY_NB"), (True, "LCG_CONFLICT_NB")])
    def test_solve_fzn_statistics_start_with_the_names_of_the_specification(self, lcg: bool, failures: str) -> None:
        # the tools of MiniZinc read nodes, failures, solveTime, ... for each solver; the counters of NuCS follow
        text = (
            "array [1..4] of var 0..2: x;\n"
            + "".join(f"constraint int_ne(x[{i}], x[{j}]);\n" for i in range(1, 5) for j in range(i + 1, 5))
            + "solve satisfy;\n"
        )
        out = io.StringIO()
        run(build_model(parse(text)), out, statistics=True, lcg=lcg)
        lines = [
            line[len("%%%mzn-stat: ") :] for line in out.getvalue().splitlines() if line.startswith("%%%mzn-stat: ")
        ]
        statistics = dict(line.split("=", 1) for line in lines)
        assert [line.split("=")[0] for line in lines[:10]] == [
            "solutions",
            "nodes",
            "failures",
            "restarts",
            "peakDepth",
            "propagations",
            "variables",
            "propagators",
            "initTime",
            "solveTime",
        ]
        assert statistics["solutions"] == statistics["SOLUTION_NB"] == "0"
        assert statistics["nodes"] == statistics["SOLVER_CHOICE_NB"]
        assert statistics["failures"] == statistics[failures] != "0"
        assert statistics["propagations"] == statistics["PROPAGATOR_FILTER_NB"]
        assert (statistics["variables"], statistics["propagators"]) == ("4", "6")
        assert float(statistics["solveTime"]) == int(statistics["SOLVER_ELAPSED_TIME_MS"]) / 1000
        assert float(statistics["initTime"]) >= 0

    def test_solve_fzn_a_seed_fixes_the_random_choices(self) -> None:
        # indomain_random draws with the generator of the jitted code: the seed of -r must reach it
        text = (
            "array [1..6] of var 1..50: x :: output_array([1..6]);\n"
            + "constraint all_different_int(x);\n"
            + "solve :: int_search(x, input_order, indomain_random, complete) satisfy;\n"
        )

        def solve(seed: int) -> str:
            out = io.StringIO()
            run(build_model(parse(text)), out, random_seed=seed)
            return out.getvalue()

        assert solve(7) == solve(7)
        assert solve(7) != solve(8)

    @pytest.mark.parametrize("seed", [-1, 1 << 32])
    def test_solve_fzn_a_seed_out_of_32_bits_is_refused(self, seed: int) -> None:
        # the generator of Numba would take it modulo 2^32, so that two seeds would give the same search
        with pytest.raises(ValueError, match="random seed"):
            run(build_model(parse("var 0..2: x :: output_var;\nsolve satisfy;")), io.StringIO(), random_seed=seed)

    @pytest.mark.parametrize(
        "free_search,lcg,expected_lcg",
        [
            (True, None, True),  # the free search learns by default (design/proposals/lcg.md, 7.0, step 26)
            (False, None, False),  # the fixed search does not
            (True, False, False),  # --no-lcg
            (False, True, True),  # --lcg
        ],
    )
    def test_run_solver_of_the_mode(self, free_search: bool, lcg: bool | None, expected_lcg: bool) -> None:
        # 3 pigeons in 2 holes: only LcgSolver prints the statistics of the learning
        text = "array [1..3] of var 0..1: x;\nconstraint all_different_int(x);\nsolve satisfy;\n"
        out = io.StringIO()
        run(build_model(parse(text)), out, statistics=True, free_search=free_search, lcg=lcg)
        assert "=====UNSATISFIABLE=====" in out.getvalue()
        assert ("%%%mzn-stat: LCG_CONFLICT_NB=" in out.getvalue()) == expected_lcg

    @pytest.mark.parametrize("free_search,lcg", [(False, False), (True, False), (False, True), (True, True)])
    def test_run_free_search_finds_the_optimum(self, free_search: bool, lcg: bool) -> None:
        # the free search ignores the annotation's order and values, and must still prove the optimum
        text = (
            "array [1..4] of var 0..3: x;\nvar 0..12: s;\n"
            + "".join(f"constraint int_ne(x[{i}], x[{j}]);\n" for i in range(1, 5) for j in range(i + 1, 5))
            + "constraint int_lin_eq([1, 1, 1, 1, -1], [x[1], x[2], x[3], x[4], s], 0);\n"
            + "solve :: int_search(x, input_order, indomain_max, complete) minimize x[1];\n"
        )
        out = io.StringIO()
        run(
            build_model(parse(text)),
            out,
            free_search=free_search,
            last_conflict=True,
            restart=RestartPolicy(RESTART_LUBY, 1),
            lcg=lcg,
        )
        assert "==========" in out.getvalue()  # the optimum is proven

    @pytest.mark.parametrize("lcg", [False, True])
    def test_run_free_search_heuristics_of_the_mode(self, lcg: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        # the LCG mode gets the free search of the activities and the saved values (design/proposals/lcg.md, 6.3)
        modes: list[bool] = []

        def free_search_heuristics_spy(model: FznModel, lcg: bool = False) -> list[Search]:
            modes.append(lcg)
            return free_search_heuristics(model, lcg)

        monkeypatch.setattr(runner, "free_search_heuristics", free_search_heuristics_spy)
        run(build_model(parse("var 0..3: x;\nsolve satisfy;")), io.StringIO(), free_search=True, lcg=lcg)
        assert modes == [lcg]

    @pytest.mark.parametrize("lcg", [False, True])
    def test_solve_fzn_all_solutions_terminator(self, lcg: bool) -> None:
        out = solve_fzn(
            "var 1..3: x :: output_var;\nvar 1..3: y :: output_var;\nconstraint int_lt(x, y);\nsolve satisfy;",
            all_solutions=True,
            lcg=lcg,
        )
        assert out.count("----------") == 3
        assert out.strip().endswith("==========")

    @pytest.mark.parametrize("lcg", [False, True])
    def test_solve_fzn_no_variable(self, lcg: bool) -> None:
        # the compilation can fix all the variables: the FlatZinc then has none, and its one solution is empty
        assert solve_fzn("solve satisfy;", all_solutions=True, lcg=lcg) == "----------\n==========\n"

    @pytest.mark.parametrize("lcg", [False, True])
    def test_solve_fzn_unsatisfiable(self, lcg: bool) -> None:
        out = solve_fzn("var 1..2: x :: output_var;\nconstraint int_eq(x, 5);\nsolve satisfy;", lcg=lcg)
        assert out.strip() == "=====UNSATISFIABLE====="
