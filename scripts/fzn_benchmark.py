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
"""
Run the FlatZinc benchmark models and report, per model, which propagators they actually exercise.

Usage:
    NUMBA_CACHE_DIR=.numba/cache python scripts/fzn_benchmark.py
    NUMBA_CACHE_DIR=.numba/cache python scripts/fzn_benchmark.py --only gcc_roster --timeout 30
    NUMBA_CACHE_DIR=.numba/cache python scripts/fzn_benchmark.py --coverage --json logs/fzn.json
    NUMBA_CACHE_DIR=.numba/cache python scripts/fzn_benchmark.py --lcg --only gcc_roster
    NUMBA_CACHE_DIR=.numba/cache python scripts/fzn_benchmark.py --warm-up --only gcc_roster

The models in ``datasets/fzn`` exist to cover what the Python examples in ``nucs/examples`` do not.
Most of NuCS's globals are reachable only through FlatZinc -- ``value_precede_chain``, ``bin_packing_load``,
a ``count`` over a long array, ``regular``, ``nvalue`` -- and a propagator no model posts cannot be
measured, which repeatedly left changes to those propagators undecidable rather than decided. Hence
``--coverage``, which answers the question those investigations kept needing: for each propagator, is
there a model that calls it, and how hot is it.

Each model is compiled with ``minizinc --solver nucs`` (so it goes through NuCS's own globals library)
into a ``.fzn`` cached beside it, and is then solved in a child process, which is what makes the timeout
enforceable and keeps one model's failure off the rest of the run.

With ``--lcg``, an ``LcgSolver`` solves each model, with the search of the model and the settings of
``fzn-nucs --lcg``. Without it, a ``BacktrackSolver`` solves each model: a change to an explain function, to the
learned clauses or to the conflict analysis is measured only with ``--lcg``.

The time column is the time of the search only. In a new process, the first solve also loads the search loop from
the Numba cache (some ms), or compiles it when the cache is cold (seconds): the report marks such a time with JIT
(see jit_activity.py). With ``--warm-up``, each child solves its model once before the timed solve, so that the time
has no JIT work; ab_benchmark.py always uses it.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jit_activity import JitActivity, watch_jit
from rich.console import Console
from rich.table import Table

if TYPE_CHECKING:
    from nucs.problems.problem import Problem
    from nucs.solvers.tree_search_solver import TreeSearchSolver

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "datasets" / "fzn"
NUCS_SOLVER_ID = "org.nucs.nucs"
MINIZINC = os.environ.get("MINIZINC") or shutil.which("minizinc")


def annotation_of(mzn: Path, key: str) -> str | None:
    """
    Returns a ``% nucs-<key>: value`` annotation from a model, or None when it declares none.

    :param mzn: the model to read
    :type mzn: Path
    :param key: the annotation name, without the ``nucs-`` prefix
    :type key: str

    :return: the annotation's value
    :rtype: Optional[str]
    """
    prefix = f"% nucs-{key}:"
    for line in mzn.read_text().splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()
    return None


def target_of(mzn: Path) -> str | None:
    """
    Returns the propagator a model exists to exercise, declared in it as ``% nucs-target: NAME``.

    A model is worth keeping only if it actually calls the propagator it was written for, and the hottest
    three are often the reifications and linear terms FlatZinc lowers everything else into. Declaring the
    target is what lets the report say whether the model still earns its place.

    :param mzn: the model to read
    :type mzn: Path

    :return: the algorithm name, or None when the model declares none
    :rtype: Optional[str]
    """
    return annotation_of(mzn, "target")


def compile_model(mzn: Path, rebuild: bool = False) -> Path:
    """
    Compiles a model to FlatZinc through NuCS's globals library, caching the result beside the source. The cached
    FlatZinc is out of date when the model, its data or a file of the library is newer.

    :param mzn: the model to compile
    :type mzn: Path
    :param rebuild: whether to compile even when the cached FlatZinc is up to date
    :type rebuild: bool

    :return: the path of the compiled FlatZinc
    :rtype: Path
    """
    if MINIZINC is None:
        raise RuntimeError("minizinc is not on PATH; set MINIZINC or install it")
    fzn = mzn.with_suffix(".fzn")
    dzn = mzn.with_suffix(".dzn")
    # a change to the globals library changes the FlatZinc of a model, as a change to the model does; the time of the
    # directory changes when a file is added or removed
    library = library_dir()
    sources = [mzn, *([dzn] if dzn.exists() else []), library, *library.glob("*.mzn")]
    if not rebuild and fzn.exists() and fzn.stat().st_mtime >= max(source.stat().st_mtime for source in sources):
        return fzn
    command = [MINIZINC, "-c", "--solver", "nucs", str(mzn)]
    if dzn.exists():
        command += ["-d", str(dzn)]
    command += ["--output-fzn-to-file", str(fzn)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return fzn


@cache
def library_dir() -> Path:
    """
    Returns the globals library that ``minizinc --solver nucs`` reads: the mznlib of the registered NuCS, which can be
    the library of another checkout than this one.

    :return: the directory of the library
    :rtype: Path
    """
    assert MINIZINC is not None
    result = subprocess.run([MINIZINC, "--solvers-json"], check=True, capture_output=True, text=True)
    for solver in json.loads(result.stdout):
        if solver["id"] == NUCS_SOLVER_ID:
            return Path(solver["mznlib"])
    raise RuntimeError("minizinc does not list NuCS; run fzn-nucs --register")


def solve(fzn: Path, all_solutions: bool = False, lcg: bool = False, warm_up: bool = False) -> dict[str, Any]:
    """
    Solves one compiled model and returns its statistics, including the per-propagator call counts.

    The time is that of the search only, and the result gives the events of the JIT in it (see jit_activity.py).
    Without warm_up, the first solve of a process loads the search loop from the Numba cache, or compiles it when the
    cache is cold, and the time includes that work.

    :param fzn: the compiled FlatZinc to solve
    :type fzn: Path
    :param all_solutions: whether to enumerate every solution rather than stop at the first. A satisfiable
        model is often solved greedily, which exercises its propagators barely at all; enumerating makes
        the search depth a property of the instance size, and so tunable
    :type all_solutions: bool
    :param lcg: whether an LcgSolver solves the model, with the settings of ``fzn-nucs --lcg``, instead of a
        BacktrackSolver
    :type lcg: bool
    :param warm_up: whether to solve the model once before, in the same process, and to discard that solve. The search
        is deterministic, so the timed solve then calls only jitted functions that are already loaded
    :type warm_up: bool

    :return: the model's statistics, its propagator counts by algorithm name, and its arities
    :rtype: Dict[str, Any]
    """
    from nucs.problems.problem import INFO_ALGORITHM, OFFSETS_VARIABLE
    from nucs.propagators.propagators import get_algorithm_names
    from nucs.statistics import STATS_ALG_IDX_FILTER_NB, STATS_ALG_IDX_FILTER_NO_CHANGE_NB, STATS_ALG_WIDTH, STATS_MAX

    if warm_up:
        _search(fzn, all_solutions, lcg)
    problem, solver, found, elapsed, activity = _search(fzn, all_solutions, lcg)
    names = get_algorithm_names()
    # arity is a property of the posted propagator, not of the algorithm, so the widest one posted is what
    # says whether this model exercises an algorithm at the size where its cost lives
    arity: dict[str, int] = {}
    for propagator in range(problem.propagator_nb):
        name = names[problem.propagator_infos[propagator, INFO_ALGORITHM]]
        width = int(problem.offsets[propagator + 1, OFFSETS_VARIABLE] - problem.offsets[propagator, OFFSETS_VARIABLE])
        arity[name] = max(arity.get(name, 0), width)
    calls = {}
    for algorithm, name in enumerate(names):
        base = STATS_MAX + STATS_ALG_WIDTH * algorithm
        count = int(solver.statistics[base + STATS_ALG_IDX_FILTER_NB])
        if count:
            calls[name] = (count, int(solver.statistics[base + STATS_ALG_IDX_FILTER_NO_CHANGE_NB]), arity.get(name, 0))
    return {
        "solved": found,
        "elapsed_ms": round(elapsed * 1000, 1),
        "variables": int(problem.domain_nb),
        "propagators": int(problem.propagator_nb),
        "statistics": solver.get_statistics_as_dictionary(),
        "calls": calls,
        **activity.as_dict(),
    }


def _search(
    fzn: Path, all_solutions: bool, lcg: bool
) -> tuple["Problem", "TreeSearchSolver", bool, float, JitActivity]:
    """
    Builds the model and its solver, and runs the search, as solve describes.

    :param fzn: the compiled FlatZinc to solve
    :type fzn: Path
    :param all_solutions: whether to enumerate every solution
    :type all_solutions: bool
    :param lcg: whether an LcgSolver solves the model
    :type lcg: bool

    :return: the problem, the solver after the search, whether it found a solution, the time of the search in seconds,
        and the events of the JIT during the search
    :rtype: tuple[Problem, TreeSearchSolver, bool, float, JitActivity]
    """
    from nucs.fzn.model import build_model
    from nucs.fzn.parser import parse
    from nucs.fzn.search_annotations import search_heuristics
    from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver

    model = build_model(parse(fzn.read_text()))
    problem = model.problem
    objective = None if model.solve.objective is None else model.var_index_of(model.solve.objective)
    if lcg:
        # imported here, and not at the top: the runner of the current checkout also runs older commits for
        # ab_benchmark.py, and a commit before LcgSolver can still run the models without --lcg
        from nucs.fzn.search_annotations import search_options
        from nucs.solvers.lcg.lcg_solver import LcgSolver

        last_conflict, restart_policy, _ = search_options(model, False, None, None, True)
        solver: TreeSearchSolver = LcgSolver(
            problem,
            searches=search_heuristics(model),
            log_level="ERROR",
            restart_policy=restart_policy,
            last_conflict=last_conflict,
        )
    else:
        solver = BacktrackSolver(problem, searches=search_heuristics(model), log_level="ERROR")
    if model.solve.kind != "satisfy":
        from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
        from nucs.solvers.solver import OPTIM_PRUNE

        bound = DOMAIN_MIN if model.solve.kind == "minimize" else DOMAIN_MAX
    with watch_jit() as activity:
        started = time.perf_counter()
        if model.solve.kind == "satisfy":
            if all_solutions:
                found = sum(1 for _ in solver.solve()) > 0
            else:
                found = next(solver.solve(), None) is not None
        else:
            assert objective is not None
            found = False
            for _ in solver.optimize(objective, bound, OPTIM_PRUNE):
                found = True
        elapsed = time.perf_counter() - started
    return problem, solver, found, elapsed, activity


def _run_isolated(mzn: Path, timeout: float, lcg: bool, warm_up: bool) -> dict[str, Any]:
    """
    Runs one model in a child process, so that a timeout can be enforced and a crash contained.

    :param mzn: the model to run
    :type mzn: Path
    :param timeout: how many seconds to allow
    :type timeout: float
    :param lcg: whether an LcgSolver solves the model
    :type lcg: bool
    :param warm_up: whether the child solves the model once before the timed solve
    :type warm_up: bool

    :return: the child's result, or a record saying it timed out or failed
    :rtype: Dict[str, Any]
    """
    try:
        completed = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--child",
                str(mzn),
                *(["--lcg"] if lcg else []),
                *(["--warm-up"] if warm_up else []),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env={**os.environ, "NUMBA_CACHE_DIR": os.environ.get("NUMBA_CACHE_DIR", ".numba/cache")},
        )
    except subprocess.TimeoutExpired:
        return {"status": f"timeout >{timeout:g}s"}
    if completed.returncode != 0:
        tail = (completed.stderr or "").strip().splitlines()
        return {"status": "FAILED: " + (tail[-1][:80] if tail else "no output")}
    return {"status": "ok", **json.loads(completed.stdout.strip().splitlines()[-1])}


def _report(console: Console, results: list[tuple[str, dict[str, Any]]]) -> None:
    table = Table(title="FlatZinc benchmark models", title_justify="left")
    columns = ("model", "vars", "time", "nodes", "target propagator", "calls", "nc", "arity", "hottest")
    for column in columns:
        table.add_column(
            column, justify="right" if column in ("vars", "time", "nodes", "calls", "nc", "arity") else "left"
        )
    jit_models = []
    for name, result in results:
        if result["status"] != "ok":
            table.add_row(name, "-", result["status"], *["-"] * 6)
            continue
        # a runner of an older commit (ab_benchmark.py --own-runners) does not count the events of the JIT
        jit = result.get("jit_lock_nb", 0) > 0
        if jit:
            jit_models.append(name)
        target = result.get("target")
        entry = result["calls"].get(target) if target else None
        hot = sorted(result["calls"].items(), key=lambda item: -item[1][0])[:1]
        table.add_row(
            name,
            f"{result['variables']:,}",
            f"{result['elapsed_ms']:,.0f} ms" + (" [yellow]JIT[/yellow]" if jit else ""),
            f"{result['statistics'].get('ALG_BC_NB', 0):,}",
            target or "-",
            f"{entry[0]:,}" if entry else "[red]0[/red]",
            f"{100 * entry[1] / entry[0]:.0f}%" if entry else "-",
            str(entry[2]) if entry else "-",
            "  ".join(f"{n}={c:,}" for n, (c, _, _) in hot),
        )
    console.print(table)
    if jit_models:
        console.print(
            f"[yellow]JIT: the time of {', '.join(jit_models)} includes loads from the Numba cache or compilations; "
            "--warm-up removes them[/yellow]"
        )


def _coverage(console: Console, results: list[tuple[str, dict[str, Any]]]) -> None:
    from nucs.propagators.propagators import get_algorithm_names

    totals: dict[str, tuple[int, int]] = {}
    for _, result in results:
        if result["status"] != "ok":
            continue
        for name, (count, _, wide) in result["calls"].items():
            previous = totals.get(name, (0, 0))
            totals[name] = (previous[0] + count, max(previous[1], wide))
    table = Table(title="Propagator coverage", title_justify="left")
    table.add_column("propagator")
    table.add_column("calls", justify="right")
    table.add_column("widest posted", justify="right")
    for name in sorted(get_algorithm_names()):
        if name == "DUMMY":
            continue
        calls, wide = totals.get(name, (0, 0))
        style = None if calls else "dim red"
        table.add_row(name, f"{calls:,}" if calls else "never called", str(wide) if calls else "-", style=style)
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--only", action="append", default=[], help="run only these models, repeatable")
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds allowed per model")
    parser.add_argument("--rebuild", action="store_true", help="recompile the FlatZinc even when it is up to date")
    parser.add_argument("--coverage", action="store_true", help="also report which propagators went uncalled")
    parser.add_argument("--json", help="also write the raw results to this file")
    parser.add_argument("--lcg", action="store_true", help="solve with LcgSolver, as fzn-nucs --lcg")
    parser.add_argument(
        "--warm-up",
        action="store_true",
        help="solve each model once before the timed solve, in the same process, so that the time has no JIT work",
    )
    args = parser.parse_args()
    if args.child:
        child = Path(args.child)
        every = annotation_of(child, "solve") == "all"
        print(json.dumps({**solve(compile_model(child), every, args.lcg, args.warm_up), "target": target_of(child)}))
        return
    console = Console(width=200)
    models = sorted(MODEL_DIR.glob("*.mzn"))
    if args.only:
        models = [m for m in models if m.stem in args.only]
    results = []
    for mzn in models:
        compile_model(mzn, args.rebuild)
        results.append((mzn.stem, _run_isolated(mzn, args.timeout, args.lcg, args.warm_up)))
    _report(console, results)
    if args.coverage:
        _coverage(console, results)
    if args.json:
        Path(args.json).write_text(json.dumps(dict(results), indent=1))


if __name__ == "__main__":
    main()
