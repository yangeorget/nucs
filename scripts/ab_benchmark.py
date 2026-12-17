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
Compares the speed of two commits of NuCS with the protocol of design/benchmarking.md.

Usage:
    python scripts/ab_benchmark.py main --only magic_sequence_200
    python scripts/ab_benchmark.py main HEAD --only count_eq_shifts --only gcc_roster --runs 8 --json logs/ab.json
    python scripts/ab_benchmark.py main --only gcc_roster --lcg

A model is a key of scripts/benchmark.py (a Python example) or the stem of a model in datasets/fzn (a FlatZinc
model). The script does these steps of the protocol:

- It measures two commits, never the working tree: it tells you when HEAD has changes that are not committed.
- It puts each commit in its own git worktree, runs it with PYTHONPATH set to that worktree, and stops when
  nucs.__file__ is not in the worktree.
- It gives each commit a new Numba cache, and makes one run of each model that it discards. Thus no stale constant
  comes from the cache, and the wall times include no compilation.
- In each run, the runner solves the model two times in the same process (--warm-up), and only the second solve is
  timed. The first solve of a process loads the search loop from the Numba cache, also when the cache is warm, and a
  jitted function that only an event calls (a restart, the reduction of the learned clauses) loads when the search
  first reaches it. The search is deterministic, so the second solve calls only loaded functions. The runner counts
  the events of the JIT during the timed solve (scripts/jit_activity.py), and the script stops when a timed solve
  had one.
- It always runs a control model (--control, queens_12 if you give none), in the same command as the subjects.
- It changes the order of the two commits at each run, and gives the ratio for each order.
- It gives each run an environment variable of random length, and gives the median of the runs.
- It compares all the counters of the two commits, and for a FlatZinc model, the calls of each propagator.

The runners are the scripts/benchmark.py and scripts/fzn_benchmark.py of the current checkout, for the two
commits. Thus the two commits solve the same models with the same settings. A runner uses the API of NuCS, and the
FlatZinc runner also uses its internals: when a commit does not have them, give --own-runners, and each commit uses
its own runners. Then check that the two runners make the same model. The two commits always solve the .mzn files
of the current checkout, and the first commit that runs a model flattens it one time, so a change to
nucs/fzn/share is not measured. When the builtins of the two commits read a FlatZinc name in different ways, the two
commits solve different models: across 44ab1ba9, fzn_count_leq and fzn_count_geq change meaning, so do not compare
count_shifts, or a model with at_most, at_least, or count(...) <= k or >= k.

With --lcg, an LcgSolver solves the FlatZinc models (fzn_benchmark.py --lcg), so a change to an explain function or
to the learned clauses is measured. The Python models, the default control included, run as without it: they still
show the drift of the run order. A commit before LcgSolver cannot run with --lcg.
"""

import argparse
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from nucs.statistics import STATS_LBL_SOLVER_ELAPSED_TIME

ROOT = Path(__file__).resolve().parent.parent
PYTHON_RUNNER = Path("scripts") / "benchmark.py"
FZN_RUNNER = Path("scripts") / "fzn_benchmark.py"
FZN_MODEL_DIR = ROOT / "datasets" / "fzn"

DEFAULT_CONTROL = "queens_12"
DEFAULT_RUN_NB = 6
DEFAULT_TIMEOUT_S = 600.0

# Rule 8 of design/benchmarking.md: the length of this variable moves the stack of the solver.
PADDING_VARIABLE = "NUCS_AB_PADDING"
PADDING_MAX_SZ = 4088
PADDING_STEP = 8

# The difference that is a result (rule 6 of design/benchmarking.md).
RESULT_THRESHOLD = 0.05
# The solve time is a whole number of ms: under this time, 1 ms is more than RESULT_THRESHOLD.
SHORT_SOLVE_MS = 100

# These values are not counters of the search: a change to the memory, to the clock or to the JIT changes them.
JIT_LOCK_KEY = "jit_lock_nb"
IGNORED_KEYS = {
    "name",
    STATS_LBL_SOLVER_ELAPSED_TIME,
    "PEAK_RSS_KB",
    "CHOICEPOINT_BYTES",
    JIT_LOCK_KEY,
    "jit_compile_nb",
}
# The option of the runners that solves the model once before the timed solve (see jit_activity.py).
WARM_UP_OPTION = "--warm-up"

SIDE_A = "A"
SIDE_B = "B"


@dataclass
class Side:
    """
    One of the two commits of an A/B comparison, with its worktree, its cache and its runs.
    """

    label: str
    ref: str
    commit: str
    worktree: Path
    cache_dir: Path
    # the checkout whose scripts/benchmark.py and scripts/fzn_benchmark.py run the models of this commit
    runner_root: Path
    # for each model, the runs in order; each run is (the order of the run, the solve time, the wall time)
    times: dict[str, list[tuple[int, float, float]]] = field(default_factory=dict)
    # for each model, the counters of each run
    counters: dict[str, list[dict[str, int]]] = field(default_factory=dict)
    # the models whose runner does not count the events of the JIT (an older runner, with --own-runners)
    unguarded_models: set[str] = field(default_factory=set)

    def environment(self, padding_sz: int) -> dict[str, str]:
        """
        Returns the environment of a run of this commit.

        :param padding_sz: the length of the padding variable
        :type padding_sz: int

        :return: the environment
        :rtype: dict[str, str]
        """
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(self.worktree)
        environment["NUMBA_CACHE_DIR"] = str(self.cache_dir)
        environment[PADDING_VARIABLE] = "x" * padding_sz
        return environment


def git(*arguments: str) -> str:
    """
    Runs a git command in the current checkout and returns its output.

    :param arguments: the arguments of the git command
    :type arguments: str

    :return: the output, with no spaces at the ends
    :rtype: str
    """
    return subprocess.run(["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def runner_command(runner_root: Path, model: str, lcg: bool) -> list[str]:
    """
    Returns the command that runs one model in a child process and prints its statistics as JSON.

    :param runner_root: the checkout whose runner scripts run the model
    :type runner_root: Path
    :param model: a key of scripts/benchmark.py or the stem of a model in datasets/fzn
    :type model: str
    :param lcg: whether an LcgSolver solves a FlatZinc model; a Python model ignores it
    :type lcg: bool

    :return: the command
    :rtype: list[str]
    """
    mzn = FZN_MODEL_DIR / f"{model}.mzn"  # always the model of the current checkout, so the two commits solve it
    if mzn.exists():
        runner = runner_root / FZN_RUNNER
        command = [sys.executable, str(runner), "--child", str(mzn), *(["--lcg"] if lcg else [])]
    else:
        runner = runner_root / PYTHON_RUNNER
        command = [sys.executable, str(runner), "--child", model]
    # the runners of an older commit (--own-runners) can lack the option: run_once then warns that the time can
    # include the JIT
    if WARM_UP_OPTION in runner.read_text():
        command.append(WARM_UP_OPTION)
    return command


def counters_of(result: dict[str, Any]) -> dict[str, int]:
    """
    Returns the counters of a run that must be the same for two commits that search the same tree.

    :param result: the JSON that a runner prints
    :type result: dict[str, Any]

    :return: the counters by name, with the calls of each propagator for a FlatZinc model
    :rtype: dict[str, int]
    """
    flat = result.get("statistics", result)  # the FlatZinc runner nests the statistics
    counters = {key: int(value) for key, value in flat.items() if key not in IGNORED_KEYS}
    for name, call in result.get("calls", {}).items():
        counters[f"calls[{name}]"] = int(call[0])
    return counters


def run_once(side: Side, model: str, padding_sz: int, timeout: float, lcg: bool) -> tuple[float, float, dict[str, int]]:
    """
    Runs one model one time for one commit.

    :param side: the commit
    :type side: Side
    :param model: the model
    :type model: str
    :param padding_sz: the length of the padding variable
    :type padding_sz: int
    :param timeout: the number of seconds before the run is stopped
    :type timeout: float
    :param lcg: whether an LcgSolver solves a FlatZinc model
    :type lcg: bool

    :return: the solve time in ms, the wall time in ms, and the counters
    :rtype: tuple[float, float, dict[str, int]]
    """
    start = time.perf_counter()
    completed = subprocess.run(
        runner_command(side.runner_root, model, lcg),
        cwd=side.worktree,  # the Python examples read their data from a relative path
        env=side.environment(padding_sz),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    wall_ms = (time.perf_counter() - start) * 1000
    if completed.returncode != 0:
        tail = "\n".join(completed.stderr.strip().splitlines()[-5:])
        raise RuntimeError(
            f"{model} failed on {side.label} ({side.ref}):\n{tail}\n"
            "An old commit can lack an API that the runners of the current checkout use: try --own-runners."
        )
    try:
        result = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as error:
        raise RuntimeError(f"{model} on {side.label} ({side.ref}) printed no statistics: {error}") from error
    # the FlatZinc runner gives the events of the JIT beside its statistics, the Python runner among them
    jit_lock_nb = result.get(JIT_LOCK_KEY)
    if jit_lock_nb is None:
        side.unguarded_models.add(model)
    elif jit_lock_nb > 0:
        raise RuntimeError(
            f"{model} on {side.label} ({side.ref}): the timed solve had {jit_lock_nb} events of the Numba JIT (loads or "
            "compilations), so its time is not the time of the search. The search of the warm-up solve and of the "
            "timed solve must be the same: is it random, or does it depend on the clock?"
        )
    solve_ms = float(result.get("statistics", result)[STATS_LBL_SOLVER_ELAPSED_TIME])
    return solve_ms, wall_ms, counters_of(result)


def check_import(side: Side) -> str:
    """
    Stops the comparison when the commit does not import NuCS from its worktree.

    :param side: the commit
    :type side: Side

    :return: the path of the nucs package that the commit imports
    :rtype: str
    """
    completed = subprocess.run(
        # -P: with -c, Python puts the current directory first on sys.path, and the check would pass whatever
        # PYTHONPATH is; the runners are scripts, so their first entry is scripts/, which has no nucs
        [sys.executable, "-P", "-c", "import nucs; print(nucs.__file__)"],
        cwd=side.worktree,
        env=side.environment(0),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        tail = "\n".join(completed.stderr.strip().splitlines()[-3:])
        raise RuntimeError(f"{side.label} ({side.ref}) cannot import nucs:\n{tail}")
    path = completed.stdout.strip()
    if not Path(path).resolve().is_relative_to(side.worktree.resolve()):
        raise RuntimeError(
            f"{side.label} imports {path}, not the worktree {side.worktree}: the two commits would run the same code"
        )
    return path


def make_side(label: str, ref: str, work_dir: Path, own_runners: bool) -> Side:
    """
    Makes the worktree and the cache directory of one commit.

    :param label: A or B
    :type label: str
    :param ref: the git reference of the commit
    :type ref: str
    :param work_dir: the directory of the worktrees and of the caches
    :type work_dir: Path
    :param own_runners: True to run the models with the runner scripts of the commit, not of the current checkout
    :type own_runners: bool

    :return: the commit
    :rtype: Side
    """
    commit = git("rev-parse", "--verify", f"{ref}^{{commit}}")
    worktree = work_dir / f"worktree-{label}"
    git("worktree", "add", "--detach", str(worktree), commit)
    return Side(label, ref, commit, worktree, work_dir / f"cache-{label}", worktree if own_runners else ROOT)


def median_ratio(a: list[float], b: list[float]) -> float:
    """
    Returns the median of b divided by the median of a.

    :param a: the times of A
    :type a: list[float]
    :param b: the times of B
    :type b: list[float]

    :return: the ratio, or NaN when a list is empty or the median of A is 0
    :rtype: float
    """
    if not a or not b or statistics.median(a) == 0:
        return float("nan")
    return statistics.median(b) / statistics.median(a)


def counter_differences(a: Side, b: Side, model: str) -> tuple[list[str], bool]:
    """
    Compares the counters of the two commits on one model.

    :param a: the commit A
    :type a: Side
    :param b: the commit B
    :type b: Side
    :param model: the model
    :type model: str

    :return: the differences as "name: A -> B", and True when the counters of one commit change from run to run
    :rtype: tuple[list[str], bool]
    """
    runs_a, runs_b = a.counters[model], b.counters[model]
    unstable = any(run != runs_a[0] for run in runs_a) or any(run != runs_b[0] for run in runs_b)
    first_a, first_b = runs_a[0], runs_b[0]
    differences = [
        f"{key}: {first_a.get(key, '-')} -> {first_b.get(key, '-')}"
        for key in sorted(set(first_a) | set(first_b))
        if first_a.get(key) != first_b.get(key)
    ]
    return differences, unstable


def note_of(ratio: float, solve_ms: float, control_ratios: list[float], is_control: bool) -> str:
    """
    Tells if a ratio of solve times is a result, with rule 6 of design/benchmarking.md.

    :param ratio: the ratio B / A of the solve times
    :type ratio: float
    :param solve_ms: the shorter of the two median solve times, in ms
    :type solve_ms: float
    :param control_ratios: the same ratios for the control models
    :type control_ratios: list[float]
    :param is_control: True when the model is a control model
    :type is_control: bool

    :return: the note
    :rtype: str
    """
    if solve_ms < SHORT_SOLVE_MS:
        return f"under {SHORT_SOLVE_MS} ms: too short to measure"
    if is_control:
        return "control: moved" if abs(ratio - 1) >= RESULT_THRESHOLD else "control"
    if abs(ratio - 1) < RESULT_THRESHOLD:
        return "under 5%: no result"
    if any(abs(control - 1) >= abs(ratio - 1) for control in control_ratios):
        return "control moved as much: no result"
    return "result"


def report(console: Console, a: Side, b: Side, models: list[str], controls: list[str]) -> list[dict[str, Any]]:
    """
    Prints the table of the comparison and the counters that differ, and returns the summary.

    :param console: the console
    :type console: Console
    :param a: the commit A
    :type a: Side
    :param b: the commit B
    :type b: Side
    :param models: all the models, the subjects then the controls
    :type models: list[str]
    :param controls: the control models
    :type controls: list[str]

    :return: one summary for each model
    :rtype: list[dict[str, Any]]
    """

    def solve_times(side: Side, model: str, order: int | None = None) -> list[float]:
        return [solve for run_order, solve, _ in side.times[model] if order is None or run_order == order]

    def wall_times(side: Side, model: str) -> list[float]:
        return [wall for _, _, wall in side.times[model]]

    # a control that is too short to measure moves with the noise only, so it cannot cancel a result
    control_ratios = [
        median_ratio(solve_times(a, model), solve_times(b, model))
        for model in controls
        if min(statistics.median(solve_times(a, model)), statistics.median(solve_times(b, model))) >= SHORT_SOLVE_MS
    ]
    table = Table(title=f"\nB / A: {b.ref} ({b.commit[:8]}) / {a.ref} ({a.commit[:8]})", header_style="bold cyan")
    for column in ("Model", "A solve ms", "B solve ms", "B/A solve", "A first", "B first"):
        table.add_column(column, justify="left" if column == "Model" else "right")
    for column in ("A wall ms", "B wall ms", "B/A wall"):
        table.add_column(column, justify="right")
    table.add_column("Same tree")
    table.add_column("Note")
    summaries = []
    differences_by_model = {}
    for model in models:
        ratio = median_ratio(solve_times(a, model), solve_times(b, model))
        differences, unstable = counter_differences(a, b, model)
        differences_by_model[model] = differences
        same_tree = "unstable" if unstable else ("yes" if not differences else f"no ({len(differences)})")
        shorter_ms = min(statistics.median(solve_times(a, model)), statistics.median(solve_times(b, model)))
        note = note_of(ratio, shorter_ms, control_ratios, model in controls)
        table.add_row(
            model,
            f"{statistics.median(solve_times(a, model)):.0f}",
            f"{statistics.median(solve_times(b, model)):.0f}",
            f"{ratio:.3f}",
            f"{median_ratio(solve_times(a, model, 0), solve_times(b, model, 0)):.3f}",
            f"{median_ratio(solve_times(a, model, 1), solve_times(b, model, 1)):.3f}",
            f"{statistics.median(wall_times(a, model)):.0f}",
            f"{statistics.median(wall_times(b, model)):.0f}",
            f"{median_ratio(wall_times(a, model), wall_times(b, model)):.3f}",
            same_tree,
            note,
        )
        summaries.append(
            {
                "model": model,
                "solve_ratio": None if math.isnan(ratio) else ratio,  # NaN is not valid JSON
                "same_tree": same_tree,
                "note": note,
                "differences": differences,
            }
        )
    console.print(table)
    console.print(
        "[dim]A first / B first: the ratio of the runs where A ran first / where B ran first. When these two do not\n"
        "agree on the direction, the order of the runs makes the difference (rule 6).[/dim]"
    )
    for model, differences in differences_by_model.items():
        if differences:
            console.print(
                f"\n[bold]{model}[/bold]: the counters differ, so a time difference is not only a cost per node"
            )
            for difference in differences[:20]:
                console.print(f"  {difference}")
            if len(differences) > 20:
                console.print(f"  ... and {len(differences) - 20} more")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", help="the commit A, for example main")
    parser.add_argument("head", nargs="?", default="HEAD", help="the commit B (default HEAD)")
    parser.add_argument("--only", action="append", default=[], required=True, help="a subject model, repeatable")
    parser.add_argument("--control", action="append", default=[], help=f"a control model (default {DEFAULT_CONTROL})")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUN_NB, help="timed runs of each model and commit")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds allowed for one run")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the padding lengths")
    parser.add_argument("--work-dir", help="where to put the worktrees and the caches (default a new temp dir)")
    parser.add_argument("--keep", action="store_true", help="keep the worktrees and the caches at the end")
    parser.add_argument("--json", help="also write all the runs to this file")
    parser.add_argument(
        "--own-runners",
        action="store_true",
        help="run each commit with its own runner scripts, for a commit that the current runners cannot run",
    )
    parser.add_argument("--lcg", action="store_true", help="solve the FlatZinc models with LcgSolver")
    args = parser.parse_args()
    if os.environ.get("NUMBA_DISABLE_JIT", "0") not in ("", "0"):
        sys.exit("NUMBA_DISABLE_JIT is set: a comparison without the JIT measures the interpreter, not the solver")
    if args.runs < 5:
        sys.exit("give at least 5 runs: the result is a median (rule 8)")
    controls = list(dict.fromkeys(args.control or [DEFAULT_CONTROL]))
    models = [model for model in dict.fromkeys(args.only) if model not in controls] + controls
    console = Console(width=200)
    for ref in (args.base, args.head):
        verify = ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"]
        if subprocess.run(verify, cwd=ROOT, capture_output=True, check=False).returncode:
            sys.exit(f"{ref} is not a commit")
    if git("rev-parse", "HEAD") in (git("rev-parse", args.head), git("rev-parse", args.base)) and git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        console.print("[yellow]The working tree has changes that are not committed: they are not measured.[/yellow]")
    work_dir = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="nucs-ab-"))
    work_dir.mkdir(parents=True, exist_ok=True)
    sides: list[Side] = []
    failed = False
    try:
        sides.append(make_side(SIDE_A, args.base, work_dir, args.own_runners))
        sides.append(make_side(SIDE_B, args.head, work_dir, args.own_runners))
        a, b = sides
        if a.commit == b.commit:
            console.print("[yellow]A and B are the same commit: this is an A/A run, which shows the noise.[/yellow]")
        for side in sides:
            console.print(f"{side.label} = {side.ref} ({side.commit[:8]}) imports {check_import(side)}")
        rng = random.Random(args.seed)
        console.print("\nWarm-up: one run of each model and commit, discarded")
        for side in sides:
            for model in models:
                run_once(side, model, 0, args.timeout, args.lcg)
        for run in range(args.runs):
            order = run % 2  # 0: A first, 1: B first
            for model in models:
                for side in sides if order == 0 else sides[::-1]:
                    solve_ms, wall_ms, counters = run_once(
                        side, model, rng.randrange(0, PADDING_MAX_SZ + 1, PADDING_STEP), args.timeout, args.lcg
                    )
                    side.times.setdefault(model, []).append((order, solve_ms, wall_ms))
                    side.counters.setdefault(model, []).append(counters)
            console.print(f"  run {run + 1}/{args.runs} done ({'A first' if order == 0 else 'B first'})")
        summaries = report(console, a, b, models, controls)
        for side in sides:
            if side.unguarded_models:
                console.print(
                    f"[yellow]The runners of {side.label} ({side.ref}) do not count the events of the JIT: the solve "
                    f"times of {', '.join(sorted(side.unguarded_models))} can include loads or compilations.[/yellow]"
                )
        if args.json:
            raw = {
                side.label: {"ref": side.ref, "commit": side.commit, "times": side.times, "counters": side.counters}
                for side in sides
            }
            Path(args.json).write_text(json.dumps({"summary": summaries, "runs": raw}, indent=1))
            console.print(f"\n[dim]all the runs written to {args.json}[/dim]")
    except (RuntimeError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
        console.print(str(error), style="red", markup=False)
        failed = True
    finally:
        if not args.keep:
            for side in sides:
                git("worktree", "remove", "--force", str(side.worktree))
                shutil.rmtree(side.cache_dir, ignore_errors=True)
            if not args.work_dir:  # remove only the directory that this script made
                shutil.rmtree(work_dir, ignore_errors=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
