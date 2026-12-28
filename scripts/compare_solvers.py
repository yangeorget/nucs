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
Runs NuCS and other MiniZinc solvers on a list of instances, and compares their results.

Usage:
python scripts/compare_solvers.py ~/dev/mzn-challenge/2026/medium.txt
python scripts/compare_solvers.py medium.txt --arm nucs --arm nucs_f=nucs,-f --arm chuffed_f=chuffed,-f
python scripts/compare_solvers.py medium.txt --time-limit 20 --only kitchen --only tdtsp

The list file has one instance per line: a model, then its data file if any, relative to the list file. A line
that starts with # is a comment. The problem is the name of the directory of the model.

An arm is LABEL=SOLVER[,FLAG...]: a MiniZinc solver (nucs, gecode, choco, cp-sat, chuffed) and flags for MiniZinc.
Without --arm, the arms are those of DEFAULT_ARMS whose solver MiniZinc finds. The script uses the minizinc of the PATH
and adds no solver to it: "minizinc --solvers" lists what it can run.

The script prevents these errors, each of which gave wrong results before:

- it keeps the computer awake (caffeinate), and marks a run whose wall time is above the cap;
- it gives -i to each arm: without it, CP-SAT reports nothing at the cap;
- it gets the kind of each instance (sat, min, max) from MiniZinc, not from the model text;
- it stops when fzn-nucs does not import NuCS from this checkout, warms the Numba cache first
  (scripts/warm_cache.py), and notes each run that compiles a function;
- it ignores the objective of a run with no solution: Choco prints the bound of the objective variable;
- it reports a solver that stops before the cap with no answer as ERROR: MiniZinc gives UNKNOWN and the exit code 0
  for a crash of Choco;
- it writes each run to the CSV at once, with its arm and flags; the CSV name has the NuCS commit and the cap, and
  the same command continues a round: it skips the done runs and runs the failed ones (ERROR, KILLED) again;
- at the hard timeout, it also kills the solver, which MiniZinc starts in its own process group;
- it reports each conflict between two arms (a proof that another arm contradicts): a possible soundness bug.
"""

import argparse
import contextlib
import csv
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parent.parent
NUMBA_CACHE_DIR = ROOT / ".numba" / "cache"

# NuCS and Choco run without and with lazy clause generation; CP-SAT and Chuffed always have it, Gecode never.
DEFAULT_ARMS = ["nucs", "nucs_lcg=nucs,--lcg", "gecode", "choco", "choco_lcg=choco,-lcg", "cp-sat", "chuffed"]
DEFAULT_TIME_LIMIT_S = 120
# --time-limit does not stop the flattening, so the process gets this time more before it is stopped.
HARD_KILL_MARGIN_S = 120
# A run whose wall time is more than the cap by this margin can come from a sleep of the computer.
OVER_CAP_MARGIN_S = 30
# A solver with no complete answer runs until the cap: when it stops before this part of the cap, it failed.
EARLY_STOP_RATIO = 0.95
# When two arms are complete, the faster one wins only when the other is slower by this ratio and this time.
FASTER_RATIO = 1.5
FASTER_MIN_S = 1.0

STATUS_OPT = "OPT"
STATUS_UNSAT = "UNSAT"
STATUS_SAT = "SAT"
STATUS_UNKNOWN = "UNKNOWN"
STATUS_ERROR = "ERROR"
STATUS_KILLED = "KILLED"

KIND_SAT = "sat"
KIND_MIN = "min"
KIND_MAX = "max"

# A run is done when the CSV has it with the same arm and flags and it did not fail: so the same command runs the failed
# runs again.
FAILED = ("ERROR", "KILLED")

CSV_FIELDS = ["problem", "instance", "kind", "arm", "solver", "flags", "status", "objective", "wall_s", "rc", "note"]

STAT_RE = re.compile(r"%%%mzn-stat:\s*([A-Za-z0-9_]+)=(.*)")
# a line of a stack trace, of Java (Choco) or of Abseil (CP-SAT): it does not tell the error
STACK_TRACE_RE = re.compile(r"\s+at |\s+@ |\s*\.\.\. \d+ more|\*\*\*")
# the full number: an objective can be a float
OBJECTIVE_RE = re.compile(r'"_objective"\s*:\s*(-?[0-9][0-9.eE+-]*)')


@dataclass
class Arm:
    """
    A solver and its MiniZinc flags, with the label that names its column.
    """

    label: str
    solver: str
    flags: list[str] = field(default_factory=list)


@dataclass
class Instance:
    """
    A model and its data file, with the problem that it belongs to and the kind of its objective.
    """

    problem: str
    model: Path
    data: Path | None
    kind: str

    @property
    def name(self) -> str:
        """
        Returns the name of the instance: the data file, or the model when there is no data file.

        :return: the name
        :rtype: str
        """
        return (self.data or self.model).name


def parse_arm(text: str) -> Arm:
    """
    Parses an arm given as LABEL=SOLVER[,FLAG...], or as SOLVER only.

    :param text: the arm
    :type text: str

    :return: the arm
    :rtype: Arm
    """
    label, _, rest = text.partition("=")
    if not rest:
        return Arm(label, label)
    solver, *flags = rest.split(",")
    return Arm(label, solver, flags)


def kind_of(model: Path, data: Path | None) -> str:
    """
    Returns the kind of a model, as MiniZinc reads it: this ignores the comments and reads the included files.

    :param model: the model
    :type model: Path
    :param data: the data file, or None
    :type data: Path | None

    :return: sat, min or max
    :rtype: str
    """
    command = ["minizinc", "--model-interface-only", str(model), *([str(data)] if data else [])]
    interface = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    return {"sat": KIND_SAT, "min": KIND_MIN, "max": KIND_MAX}[interface["method"]]


def read_instances(list_file: Path, only: list[str]) -> list[Instance]:
    """
    Reads the instances of a list file.

    :param list_file: the list file
    :type list_file: Path
    :param only: the problems to keep, or all the problems when it is empty
    :type only: list[str]

    :return: the instances, in the order of the file
    :rtype: list[Instance]
    """
    instances = []
    for line in list_file.read_text().splitlines():
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        model = (list_file.parent / words[0]).resolve()
        data = (list_file.parent / words[1]).resolve() if len(words) > 1 else None
        if not only or model.parent.name in only:
            instances.append(Instance(model.parent.name, model, data, kind_of(model, data)))
    return instances


def solver_environment() -> dict[str, str]:
    """
    Returns the environment of the MiniZinc runs, with the Numba cache of this checkout.

    :return: the environment
    :rtype: dict[str, str]
    """
    return dict(os.environ, NUMBA_CACHE_DIR=str(NUMBA_CACHE_DIR), PYTHONUNBUFFERED="1")


def find_solver(solvers: list[dict], name: str) -> dict | None:
    """
    Returns the configuration of a solver, found as MiniZinc finds it: by its id or by the end of its id.

    :param solvers: the output of minizinc --solvers-json
    :type solvers: list[dict]
    :param name: the name of the solver
    :type name: str

    :return: the configuration, or None
    :rtype: dict | None
    """
    for solver in solvers:
        if solver["id"] == name or solver["id"].endswith("." + name):
            return solver
    return None


def check_nucs(solver: dict, environment: dict[str, str]) -> str:
    """
    Stops when the fzn-nucs that MiniZinc runs does not import this checkout, then warms its Numba cache.

    :param solver: the configuration of NuCS in MiniZinc
    :type solver: dict
    :param environment: the environment of the runs
    :type environment: dict[str, str]

    :return: the path of the nucs package that MiniZinc runs
    :rtype: str
    """
    executable = Path(solver["executable"])
    python = shlex.split(executable.read_text().splitlines()[0].removeprefix("#!"))  # can be "/usr/bin/env python3"
    imported = subprocess.run(
        [*python, "-P", "-c", "import nucs; print(nucs.__file__)"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if not Path(imported).resolve().is_relative_to(ROOT):
        sys.exit(f"MiniZinc runs NuCS from {imported}, not from {ROOT}: run fzn-nucs --register in this checkout")
    subprocess.run([*python, str(ROOT / "scripts" / "warm_cache.py")], env=environment, check=True)
    return imported


def parse_output(output: str, kind: str) -> tuple[str, str | None, dict[str, str]]:
    """
    Returns the status, the objective and the statistics of a MiniZinc run.

    :param output: the standard output of the run
    :type output: str
    :param kind: the kind of the instance
    :type kind: str

    :return: the status, the last objective as printed (None when there is no solution) and the statistics
    :rtype: tuple[str, str | None, dict[str, str]]
    """
    statistics = {key: value.strip() for key, value in STAT_RE.findall(output)}
    if "=====UNSATISFIABLE=====" in output:
        status = STATUS_UNSAT
    elif "==========" in output:
        status = STATUS_OPT
    elif "----------" in output:
        status = STATUS_SAT
    else:
        status = STATUS_UNKNOWN
    objectives = OBJECTIVE_RE.findall(output)
    # Choco prints the bound of the objective variable also when it found no solution
    has_solution = status in (STATUS_SAT, STATUS_OPT)
    objective = objectives[-1] if objectives and has_solution and kind != KIND_SAT else None
    return status, objective, statistics


def check_end(status: str, kind: str, rc: int, wall_s: float, time_limit_s: int, stderr: str) -> tuple[str, str]:
    """
    Returns the status and the note of a run that ended by itself, after a check that the solver did not fail.

    The exit code is not sufficient: for a crash of Choco, MiniZinc gives UNKNOWN and the exit code 0, as for a run
    that reaches the cap. A run that fails after a solution keeps its status, because the solution is valid.

    :param status: the status in the output of the run
    :type status: str
    :param kind: the kind of the instance
    :type kind: str
    :param rc: the exit code of MiniZinc
    :type rc: int
    :param wall_s: the wall time in seconds
    :type wall_s: float
    :param time_limit_s: the cap in seconds
    :type time_limit_s: int
    :param stderr: the standard error of the run
    :type stderr: str

    :return: the status and the note, which is empty when the run did not fail
    :rtype: tuple[str, str]
    """
    stopped_early = wall_s < EARLY_STOP_RATIO * time_limit_s
    if rank({"status": status, "kind": kind}) == 2 or (rc == 0 and not stopped_early):
        return status, ""
    note = "stopped before the cap" if stopped_early else f"exit code {rc}"
    if status == STATUS_SAT:
        note += " with no proof"
    errors = [line.strip() for line in stderr.splitlines() if line.strip() and not STACK_TRACE_RE.match(line)]
    if errors:
        note += f", last error line: {errors[-1][:200]}"
    return STATUS_ERROR if status == STATUS_UNKNOWN else status, note


def run_one(
    instance: Instance, arm: Arm, time_limit_s: int, environment: dict[str, str]
) -> tuple[dict[str, str], dict[str, str]]:
    """
    Runs one arm on one instance.

    :param instance: the instance
    :type instance: Instance
    :param arm: the arm
    :type arm: Arm
    :param time_limit_s: the cap in seconds
    :type time_limit_s: int
    :param environment: the environment of the run
    :type environment: dict[str, str]

    :return: the CSV row and the statistics
    :rtype: tuple[dict[str, str], dict[str, str]]
    """
    command = ["minizinc", "--solver", arm.solver, "--time-limit", str(time_limit_s * 1000), "-s", "-i"]
    command += ["--output-mode", "json", "--output-objective", *arm.flags, str(instance.model)]
    if instance.data is not None:
        command.append(str(instance.data))
    compiled_before = compiled_nb()
    start = time.monotonic()
    notes = []
    # a new session, so that kill_tree never reaches this script
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment, start_new_session=True
    )
    try:
        stdout, stderr = process.communicate(timeout=time_limit_s + HARD_KILL_MARGIN_S)
        killed = False
    except subprocess.TimeoutExpired:
        kill_tree(process.pid)
        stdout, stderr = process.communicate()  # what the run printed before the kill
        killed = True
    except BaseException:  # Ctrl-C: the solver is in another process group, so it does not get the signal
        kill_tree(process.pid)
        raise
    wall_s = time.monotonic() - start
    status, objective, statistics = parse_output(stdout, instance.kind)
    rc = process.returncode
    if killed:
        notes.append("killed at the hard timeout")
        if status == STATUS_UNKNOWN:
            status = STATUS_KILLED
    else:
        status, failure = check_end(status, instance.kind, rc, wall_s, time_limit_s, stderr)
        if failure:
            notes.append(failure)
    if wall_s > time_limit_s + OVER_CAP_MARGIN_S:
        notes.append("wall over the cap: sleep or long flattening")
    compiled = compiled_nb() - compiled_before
    if compiled > 0:
        notes.append(
            f"compiled {compiled} functions: the wall time includes the JIT, warm_cache.py does not cover them"
        )
    if not statistics and status != STATUS_KILLED:
        notes.append("no statistics")
    row = {
        "problem": instance.problem,
        "instance": instance.name,
        "kind": instance.kind,
        "arm": arm.label,
        "solver": arm.solver,
        "flags": " ".join(arm.flags),
        "status": status,
        "objective": "" if objective is None else str(objective),
        "wall_s": f"{wall_s:.2f}",
        "rc": str(rc),
        "note": "; ".join(notes),
    }
    return row, statistics


def compiled_nb() -> int:
    """
    Returns the number of compiled functions in the Numba cache of this checkout: one .nbc file per function and
    signature.

    :return: the number of the compiled functions
    :rtype: int
    """
    return sum(1 for _ in NUMBA_CACHE_DIR.rglob("*.nbc"))


def kill_tree(pid: int) -> None:
    """
    Kills a process, its descendants and their process groups.

    MiniZinc starts its solver in its own process group: a kill of the group of minizinc does not stop the solver, which
    then slows down the next runs.

    :param pid: the process
    :type pid: int
    """
    children = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True, check=False).stdout.split()
    for child in children:
        kill_tree(int(child))
    with contextlib.suppress(ProcessLookupError, PermissionError):
        group = os.getpgid(pid)
        if group != os.getpgrp():
            os.killpg(group, signal.SIGKILL)
        os.kill(pid, signal.SIGKILL)


def key_of(row: dict[str, str]) -> tuple[str, str, str, str]:
    """
    Returns the key of a run: the instance, the arm and its flags.

    :param row: the CSV row of the run
    :type row: dict[str, str]

    :return: the key
    :rtype: tuple[str, str, str, str]
    """
    return row["problem"], row["instance"], row["arm"], row["flags"]


def run_one_if_not_done(
    instance: Instance, arm: Arm, time_limit_s: int, environment: dict[str, str], done: set[tuple[str, str, str, str]]
) -> tuple[dict[str, str] | None, dict[str, str]]:
    """
    Runs one arm on one instance, unless the CSV already has this run and it did not fail.

    :param instance: the instance
    :type instance: Instance
    :param arm: the arm
    :type arm: Arm
    :param time_limit_s: the cap in seconds
    :type time_limit_s: int
    :param environment: the environment of the run
    :type environment: dict[str, str]
    :param done: the keys of the runs that are done
    :type done: set[tuple[str, str, str, str]]

    :return: the CSV row and the statistics, or None and no statistics when the run is done
    :rtype: tuple[dict[str, str] | None, dict[str, str]]
    """
    if (instance.problem, instance.name, arm.label, " ".join(arm.flags)) in done:
        return None, {}
    return run_one(instance, arm, time_limit_s, environment)


def rank(row: dict[str, str]) -> int:
    """
    Returns the completeness of a run: 2 when it is complete, 1 when it found a solution, 0 when it found nothing.

    :param row: the CSV row of the run
    :type row: dict[str, str]

    :return: the rank
    :rtype: int
    """
    if row["status"] in (STATUS_OPT, STATUS_UNSAT) or (row["kind"] == KIND_SAT and row["status"] == STATUS_SAT):
        return 2
    return 1 if row["status"] == STATUS_SAT else 0


def compare(row: dict[str, str], reference: dict[str, str]) -> int:
    """
    Compares two runs on one instance: completeness, then the objective, then the time when both are complete.

    :param row: the run of the arm
    :type row: dict[str, str]
    :param reference: the run of the reference arm
    :type reference: dict[str, str]

    :return: 1 when the arm is better, -1 when the reference is better, 0 for a tie
    :rtype: int
    """
    if rank(row) != rank(reference):
        return 1 if rank(row) > rank(reference) else -1
    if rank(row) == 1:
        if not row["objective"] or not reference["objective"]:  # the output had no objective
            return 0
        sign = 1 if row["kind"] == KIND_MAX else -1
        difference = sign * (float(row["objective"]) - float(reference["objective"]))
        return (difference > 0) - (difference < 0)
    if rank(row) == 2:
        fast, slow = sorted((float(row["wall_s"]), float(reference["wall_s"])))
        if slow > FASTER_RATIO * fast and slow - fast > FASTER_MIN_S:
            return 1 if float(row["wall_s"]) == fast else -1
    return 0


def conflicts(rows: list[dict[str, str]]) -> list[str]:
    """
    Returns the conflicts between the runs of one instance: a proof that another run contradicts.

    :param rows: the runs of the instance
    :type rows: list[dict[str, str]]

    :return: one message for each conflict
    :rtype: list[str]
    """
    messages = []
    for proof in rows:
        for other in rows:
            if proof is other or other["status"] not in (STATUS_SAT, STATUS_OPT):
                continue
            if proof["status"] == STATUS_OPT and not (proof["objective"] and other["objective"]):
                continue
            if proof["status"] == STATUS_UNSAT:
                messages.append(f"{proof['arm']} proves UNSAT, {other['arm']} found a solution")
            elif proof["status"] == STATUS_OPT and proof["kind"] != KIND_SAT:
                sign = 1 if proof["kind"] == KIND_MAX else -1
                if sign * (float(other["objective"]) - float(proof["objective"])) > 0:
                    messages.append(
                        f"{proof['arm']} proves {proof['objective']} optimal, {other['arm']} found {other['objective']}"
                    )
    return messages


def report(console: Console, rows: list[dict[str, str]], arms: list[Arm], reference: str) -> None:
    """
    Prints the results of each instance, the tally of each arm against the reference arm, and the conflicts.

    :param console: the console
    :type console: Console
    :param rows: all the runs
    :type rows: list[dict[str, str]]
    :param arms: the arms
    :type arms: list[Arm]
    :param reference: the label of the reference arm
    :type reference: str
    """
    by_instance: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for row in rows:
        by_instance.setdefault((row["problem"], row["instance"]), {})[row["arm"]] = row
    table = Table(title="\nResults (status objective wall)", header_style="bold cyan")
    table.add_column("Problem")
    table.add_column("Kind")
    for arm in arms:
        table.add_column(arm.label, justify="right")
    tallies = {arm.label: [0, 0, 0] for arm in arms if arm.label != reference}
    all_conflicts = []
    for (problem, instance), runs in by_instance.items():
        cells = []
        for arm in arms:
            run = runs.get(arm.label)
            cells.append("-" if run is None else f"{run['status']} {run['objective']} {float(run['wall_s']):.1f}s")
        table.add_row(problem, next(iter(runs.values()))["kind"], *cells)
        for label, tally in tallies.items():
            if label in runs and reference in runs:
                tally[1 - compare(runs[label], runs[reference])] += 1
        all_conflicts += [f"{problem} ({instance}): {message}" for message in conflicts(list(runs.values()))]
    console.print(table)
    for label, (won, tied, lost) in tallies.items():
        console.print(f"{label} against {reference}: {won} won, {tied} tied, {lost} lost")
    if all_conflicts:
        console.print("\n[bold red]Conflicts: a proof that another arm contradicts (check for a soundness bug)[/]")
        for message in all_conflicts:
            console.print(f"  {message}", markup=False)
    notes = [row for row in rows if row["note"]]
    if notes:
        console.print("\n[bold]Notes[/bold]")
        for row in notes:
            console.print(f"  {row['problem']} {row['arm']}: {row['note']}", markup=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instances", type=Path, help="the list file of the instances")
    parser.add_argument("--arm", action="append", default=[], help="LABEL=SOLVER[,FLAG...], repeatable")
    parser.add_argument("--time-limit", type=int, default=DEFAULT_TIME_LIMIT_S, help="the cap of a run in seconds")
    parser.add_argument("--only", action="append", default=[], help="run only this problem, repeatable")
    parser.add_argument("--reference", help="the arm that the tallies compare with (default the first arm)")
    parser.add_argument("--tag", help="the name of this round in the output files (default the NuCS commit)")
    parser.add_argument("--out", type=Path, help="the directory of the output files (default that of the list)")
    args = parser.parse_args()
    console = Console(width=200)
    environment = solver_environment()
    solvers = json.loads(
        subprocess.run(
            ["minizinc", "--solvers-json"], capture_output=True, text=True, env=environment, check=True
        ).stdout
    )
    if args.arm:
        arms = [parse_arm(text) for text in args.arm]
        missing = [arm.solver for arm in arms if find_solver(solvers, arm.solver) is None]
        if missing:
            sys.exit(f"MiniZinc does not find these solvers: {', '.join(missing)}")
    else:
        arms = [arm for arm in map(parse_arm, DEFAULT_ARMS) if find_solver(solvers, arm.solver) is not None]
    reference = args.reference or arms[0].label
    if reference not in {arm.label for arm in arms}:
        sys.exit(f"the reference {reference} is not the label of an arm")
    nucs = find_solver(solvers, "nucs")
    if nucs is not None and any(find_solver(solvers, arm.solver) is nucs for arm in arms):
        console.print(f"NuCS: {check_nucs(nucs, environment)}")
    commit = subprocess.run(
        ["git", "rev-parse", "--short=8", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, check=True
    )
    tag = args.tag or commit.stdout.strip() + ("-dirty" if dirty.stdout else "")
    out = args.out or args.instances.parent
    # the cap is in the name: a round with another cap does not reuse these runs
    csv_path = out / f"compare_{args.instances.stem}_{tag}_{args.time_limit}s.csv"
    json_path = csv_path.with_suffix(".json")
    instances = read_instances(args.instances, args.only)
    # the last row of a run wins: a run that failed, then ran again, has two rows
    results = {key_of(row): row for row in csv.DictReader(csv_path.open())} if csv_path.exists() else {}
    statistics = json.loads(json_path.read_text()) if json_path.exists() else {}
    done = {key for key, row in results.items() if row["status"] not in FAILED}
    if results:
        console.print(f"Continue {csv_path}: {len(done)} runs are done, {len(results) - len(done)} failed")
    console.print(f"{len(instances)} instances, arms {', '.join(arm.label for arm in arms)}, cap {args.time_limit} s")
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        # the timeout of subprocess.run uses a clock that stops when the computer sleeps; the solvers do not stop
        subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())])
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        for index, instance in enumerate(instances, 1):
            for arm in arms:  # all the arms of one instance one after the other: a drift affects them the same
                row, run_statistics = run_one_if_not_done(instance, arm, args.time_limit, environment, done)
                if row is None:
                    continue
                writer.writerow(row)
                csv_file.flush()
                results[key_of(row)] = row
                statistics[f"{instance.problem}|{instance.name}|{arm.label}"] = run_statistics
                json_path.write_text(json.dumps(statistics, indent=1, sort_keys=True))
                console.print(
                    f"[{index}/{len(instances)}] {instance.problem:30} {arm.label:10} {row['status']:8} "
                    f"{row['objective']:>10} {float(row['wall_s']):7.1f} s {row['note']}",
                    markup=False,
                )
    keys = {(i.problem, i.name, arm.label, " ".join(arm.flags)) for i in instances for arm in arms}
    report(console, [row for key, row in results.items() if key in keys], arms, reference)
    console.print(f"\n[dim]{csv_path}\n{json_path}[/dim]")


if __name__ == "__main__":
    main()
