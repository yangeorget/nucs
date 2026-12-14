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
Runs the differential test of tests/fzn/test_differential.py on many seeds, in parallel.

Usage:
    python scripts/differential_sweep.py --seeds 0:5000
    python scripts/differential_sweep.py --seeds 0:2000 --offset-index-sets --jobs 8

For each seed, the test makes a small random MiniZinc model, solves it with Gecode and Chuffed, and with NuCS with and
without lazy clause generation, and checks that all the answers are equal. The suite runs 40 seeds of the first kind and
20 of the second; with 8 processes, a sweep of 2,000 seeds takes 4 to 6 minutes.

Each seed gets one outcome:

- passed: NuCS agrees with the references.
- skipped: the references do not give an answer to trust (they disagree, or only Chuffed accepts the model).
- failed: NuCS does not agree. The report gives the model: to reproduce it, call
  assert_agrees_with_the_references(seed, ...) or solve the model with minizinc.
- error: the run stopped with an exception: a reference solver stopped with an error or did not complete its search
  (ReferenceSolverError), a timeout, or an exception of NuCS, for example FznUnsupportedError. Read the message: only
  ReferenceSolverError and a timeout come from outside NuCS.

Set MZN_SOLVER_PATH when minizinc does not list Chuffed, for example to the solvers of the MiniZinc IDE bundle. Do not
change the sources of NuCS during a sweep: each process imports them when it starts.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pytest

# the generator and the checks are those of the test, which lives in the tests package of this checkout
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.fzn.test_differential import assert_agrees_with_the_references, listed_reference_solvers

OUTCOME_PASSED = "passed"
OUTCOME_SKIPPED = "skipped"
OUTCOME_FAILED = "failed"
OUTCOME_ERROR = "error"
OUTCOMES = (OUTCOME_PASSED, OUTCOME_SKIPPED, OUTCOME_FAILED, OUTCOME_ERROR)


def run_seed(seed: int, reference_solvers: list[str], offset_index_sets: bool) -> tuple[int, str, str]:
    """
    Runs the differential test on one seed.

    :param seed: the seed of the model
    :type seed: int
    :param reference_solvers: the ids of the reference solvers
    :type reference_solvers: list[str]
    :param offset_index_sets: whether the model puts its globals on arrays whose index sets do not start at 1
    :type offset_index_sets: bool

    :return: the seed, its outcome, and the message of a skip, a failure or an error
    :rtype: tuple[int, str, str]
    """
    try:
        assert_agrees_with_the_references(seed, reference_solvers, offset_index_sets)
    except pytest.skip.Exception as skip:
        return seed, OUTCOME_SKIPPED, str(skip)
    except AssertionError as failure:
        return seed, OUTCOME_FAILED, str(failure)
    except Exception as error:  # noqa: BLE001 -- an error of one seed must not stop the sweep
        return seed, OUTCOME_ERROR, repr(error)
    return seed, OUTCOME_PASSED, ""


def parse_seeds(text: str) -> range:
    """
    Parses a range of seeds.

    :param text: FIRST:END, with END excluded
    :type text: str

    :return: the seeds
    :rtype: range
    """
    first, end = text.split(":")
    return range(int(first), int(end))


def main() -> None:
    parser = argparse.ArgumentParser(description="Runs the differential test on many seeds.")
    parser.add_argument("--seeds", type=parse_seeds, required=True, help="FIRST:END, with END excluded")
    parser.add_argument(
        "--offset-index-sets", action="store_true", help="put the globals on arrays whose index sets do not start at 1"
    )
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="the number of processes")
    parser.add_argument("--show-skips", action="store_true", help="print the reason of each skipped seed")
    args = parser.parse_args()
    reference_solvers = listed_reference_solvers()
    if not reference_solvers:
        sys.exit("minizinc lists neither Gecode nor Chuffed: set MZN_SOLVER_PATH")
    print(f"{len(args.seeds)} seeds, {args.jobs} processes, references: {', '.join(reference_solvers)}", flush=True)
    counts = dict.fromkeys(OUTCOMES, 0)
    reports: list[tuple[int, str, str]] = []
    start = time.monotonic()
    with ProcessPoolExecutor(args.jobs) as executor:
        futures = [executor.submit(run_seed, seed, reference_solvers, args.offset_index_sets) for seed in args.seeds]
        for done, future in enumerate(as_completed(futures), 1):
            seed, outcome, message = future.result()
            counts[outcome] += 1
            if outcome in (OUTCOME_FAILED, OUTCOME_ERROR) or (outcome == OUTCOME_SKIPPED and args.show_skips):
                reports.append((seed, outcome, message))
                print(f"seed {seed}: {outcome}", flush=True)
            if done % 100 == 0:
                print(f"{done}/{len(futures)} seeds in {time.monotonic() - start:.0f} s", flush=True)
    for seed, outcome, message in sorted(reports):
        print(f"\n=== seed {seed}: {outcome}\n{message}")
    print(f"\n{', '.join(f'{counts[outcome]} {outcome}' for outcome in OUTCOMES)} in {time.monotonic() - start:.0f} s")
    sys.exit(1 if counts[OUTCOME_FAILED] or counts[OUTCOME_ERROR] else 0)


if __name__ == "__main__":
    main()
