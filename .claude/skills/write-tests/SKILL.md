---
name: write-tests
description: How NuCS tests are organized and written — where a test file goes, the names of classes and methods, parametrized case tables, brute-force oracle tests, solver-level tests, and how to keep the suite fast with and without the JIT. Use when adding or editing a test under tests/, when a bug fix needs a regression test, or when deciding how to test a propagator, heuristic, solver or FlatZinc builtin.
---

# Write tests

## Where a test goes

`tests/` has the same structure as `nucs/`, with one test file for each module:

| module | test file |
|---|---|
| `nucs/solvers/buckets.py` | `tests/solvers/test_buckets.py` |
| `nucs/heuristics/domain/min_value_dom_heuristic.py` | `tests/heuristics/domain/test_min_value_dom_heuristic.py` |
| `nucs/propagators/abs_eq_propagator.py` | `tests/propagators/test_abs_eq.py` (no `_propagator` suffix) |
| `nucs/examples/queens/queens_problem.py` | `tests/examples/test_queens.py` |
| `nucs/fzn/builtins.py` | `tests/fzn/test_builtins.py` |

When the file exists, add the test to it. A new file starts with the `header.txt` banner (`write-python-code`).

## Shape

```python
class TestAbsEq(PropagatorTest):  # a propagator test extends PropagatorTest; other tests extend nothing
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            ([(-4, 4), (-5, 5)], [], PROP_CONSISTENCY, [[-4, 4], [0, 4]]),
            # y[DOMAIN_MIN] > 0 branch, x narrowed empty -> inconsistency
            ([(5, 6), (1, 3)], [], PROP_INCONSISTENCY, None),
        ],
    )
    def test_compute_domains(
        self,
        domains: list[int | tuple[int, int]],
        parameters: list[int],
        consistency_result: int,
        expected_domains: list[list[int]] | None,
    ) -> None:
        self.assert_compute_domains(compute_domains_abs_eq, domains, parameters, consistency_result, expected_domains)
```

A case that tests one branch or one rule has a comment of one line that names it.

- Each file has one class, `Test<Module>` in CamelCase.
- Each test method and each helper has the annotation `-> None`: mypy checks `tests/`.
- Give a method the name `test_<what>_<scenario>`, as a sentence about the behavior: `test_solve_all_sub_cycle_5`,
  `test_build_model_negative_unit_coefficient_linear_routes_to_sum`. Use the names that exist when they apply:
  `test_compute_domains`, `test_solve_all`, `test_find_all`, `test_find_best`, `test_soundness_against_brute_force`,
  `test_idempotent`, `test_live_set_is_sound`.
- Put the cases of one behavior in one `@pytest.mark.parametrize` table, not in copies of a method.
- When a test needs something that the environment can lack, skip the test; do not let it fail:
  `@pytest.mark.skipif(bool(NUMBA_DISABLE_JIT), reason=...)` (from `nucs.numba_helper`), or `MINIZINC is None`.

## Which test

- **Selected cases**, for the rules that the code applies: a case table with the expected result of each case. For a
  propagator, `assert_compute_domains` also checks the change report at each call, and runs a non-idempotent
  propagator to its fixpoint, as the engine does.
- **A brute-force oracle**, for code whose bugs are in cases that nobody wrote: pruning, cascading rules, index
  offsets. Make small instances and find all their solutions. Then make sure that the code never loses a solution
  (soundness), fails only when there is no solution, and, when it is idempotent, narrows nothing on a second call.
  For a propagator, `PropagatorTest.assert_sound_against_brute_force` does all of this. It also checks the
  entailment claim, the change report and the empty domains, from a box and an `is_solution` predicate.
  `random_bounds` makes the box. See `tests/propagators/test_lexleq.py::test_soundness_against_brute_force`, and
  `test_element_l_eq_alldifferent.py` for a propagator that needs another constraint (the `assumption` parameter).
  - When the space is small, examine all the instances (`itertools.product`, as in `test_mul_eq.py::test_idempotent`).
    When it is large, take a sample with a seeded `random.Random(<date>)` or `np.random.default_rng(seed)`. Always
    give a seed: you must be able to run a failure again.
  - Put the instance in the assertion message (`f"pruned ...: {bounds}"`). Then you can copy a failure into the case
    table as a regression case.
- **Solver-level**, for problems, examples, heuristics and the search: solve, and compare `solver.statistics`
  (`STATS_IDX_SOLUTION_NB`, `STATS_IDX_SOLVER_CHOICE_NB`, ...) with known counts. Do not compare one solution. A
  test on the choice or propagation counts also checks how much a propagator prunes, not only the answer.
- **A state block** (a live set, trailed data): check it along a sequence of narrowings and backtracks, with
  `assert_live_set_is_sound`.

## Each test must have a reason

- **Make sure that it fails without the change.** Revert the fix, or break the rule that the test guards, and make
  sure that the test fails. A test that passes in both cases only costs time.
  - When a script writes a broken copy of a module and then restores it, set `PYTHONDONTWRITEBYTECODE=1`. Python
    checks a `.pyc` file only by the size of the source and by its time in whole seconds. A broken copy of the same
    size, restored in the same second, keeps its bytecode, and the next run without the JIT tests the broken copy.
- **Tell what it guards** in a comment, when the name does not tell it. Also tell why you chose the size:
  `# within [-3, 3] a second call narrows nothing -- a one-pass mul_eq fails this on 496 of them`.
- **Keep it fast.** The suite runs in about 40 s with the JIT. CI also runs it with `NUMBA_DISABLE_JIT=1`, where a
  loop over thousands of instances is interpreted Python. Measure a new test in the two modes (`pytest
  --durations=10`, then again with `NUMBA_DISABLE_JIT=1`). Make the domains, the sizes and the number of iterations
  as small as possible, but large enough that the broken version still fails. When a test waits for a timeout or a
  deadline, make the wait as short as the check permits: a small multiple of the deadline, and never whole seconds.
