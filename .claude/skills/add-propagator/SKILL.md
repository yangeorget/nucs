---
name: add-propagator
description: Adds a constraint propagator to NuCS from start to end — the propagator module, its ALG_* registration, the tests, the reference documentation and, when necessary, the FlatZinc builtin. Use when implementing a new constraint or global, when a FlatZinc or MiniZinc builtin needs a native propagator, or when giving an existing propagator a vacuity check, a state block, change reporting or an explain function for LcgSolver.
---

# Add a propagator

A propagator applies one constraint with bounds filtering. Copy this checklist, and mark each step when it is done:

```
- [ ] 1. Set the name and the contract of domains and parameters
- [ ] 2. Write nucs/propagators/<name>_propagator.py
- [ ] 3. Register ALG_<NAME> in nucs/propagators/propagators.py
- [ ] 4. Write tests/propagators/test_<name>.py
- [ ] 5. Add the autofunction to docs/source/reference/reference_propagators.rst
- [ ] 6. Connect nucs/fzn/ (only for a FlatZinc builtin)
- [ ] 7. Make sure that the style checks and the tests pass
```

## 1. Name and contract

- `<name>` is the name of the constraint in snake_case (`abs_eq`, `sum_leq_c`). The suffix `_c` means a constant
  parameter.
- `domains` is an int32 array of shape `(n, 2)`. It has one `[DOMAIN_MIN, DOMAIN_MAX]` row for each variable, in an
  order that you choose. Write that order in the docstring of `compute_domains_<name>`: the callers use it.
- `parameters` is an int32 array of one dimension, which can be empty: constants, coefficients, table data.

## 2. Write the module

Start from `nucs/propagators/abs_eq_propagator.py`, the smallest example. The file banner and the docstrings follow
the `write-python-code` skill. The jitted functions follow the `write-numba-friendly-python-code` skill.

```python
def get_complexity_<name>(n: int, parameters: NDArray) -> int:
    # plain Python: an estimate of the work, which sets the order of the propagation queue; only the relative size
    # is important


@njit(cache=True)
def get_triggers_<name>(n: int, variable: int, parameters: NDArray) -> int:
    # the EVENT_MASK_* of nucs.constants that starts this propagator when `variable` is narrowed


@njit_no_refcount
def compute_domains_<name>(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    # narrow the domains in place; return PROP_INCONSISTENCY, PROP_CONSISTENCY or PROP_ENTAILMENT
```

Write `get_complexity_<name>` and `get_triggers_<name>` only when their body is specific to the propagator. Else
register a shared function of `nucs/propagators/propagators.py`:

| Body                                                       | Shared function               |
|------------------------------------------------------------|-------------------------------|
| `return 1`                                                 | `get_complexity_constant`     |
| `return n`                                                 | `get_complexity_linear`       |
| `return n * n`                                             | `get_complexity_quadratic`    |
| `return len(parameters)`                                   | `get_complexity_parameter_nb` |
| `return EVENT_MASK_MIN_MAX`                                | `get_triggers_min_max`        |
| `return EVENT_MASK_MIN if variable == 0 else EVENT_MASK_MIN_MAX` | `get_triggers_condition_min` |

Rules for `compute_domains_<name>`:

- Keep the `prop_state` parameter, also when you do not use it. Each `compute_domains` is compiled for the same
  signature of three parameters.
- Write the bounds in place: `domains[i, DOMAIN_MIN] = ...`, or through a row view `x = domains[i]`. Never assign a
  new value to a full row.
- After you narrow a variable, return `PROP_INCONSISTENCY` immediately when its `DOMAIN_MIN` is more than its
  `DOMAIN_MAX`.
- Return `PROP_ENTAILMENT` only when no later narrowing can violate the constraint. `PROP_CONSISTENCY` is always
  safe.
- Do not allocate. Each `np.empty` or `np.zeros` here costs time at each fixpoint, and does not compile with
  `@njit_no_refcount`. Get scratch space from a state block. A helper that is not inlined gets `@njit_no_refcount` too.

### Decide idempotence (for each propagator)

A `compute_domains` is idempotent when a second call, immediately after the first, changes nothing. The engine never
starts an idempotent propagator again because of its own changes (the `skip_prop_idx` parameter of `update_domains`
in `nucs/solvers/propagation_steps.py`).

Some propagators can leave filtering that is not done after one pass. An example is a set of pairwise or cascading
rules, where a change to one variable makes a change possible on a variable that the pass already did. Make such a
propagator correct in one of two ways:

- Register it with `idempotent=False`. The engine then puts it in the queue again after each call that changed a
  domain, and cheaper propagators can run between two calls. Examples: `cumulative`, `diffn`, `disjunctive`,
  `regular`.
- Loop to the fixpoint in the call, and keep `idempotent=True`. `linear_eq_c` does this, as the linear propagators of
  Gecode do: it makes 28-49% fewer calls than one pass that the engine starts again.

The default, `idempotent=True`, is the dangerous direction. If one pass makes an inconsistency that it does not find,
and nothing starts the propagator again, the solver gives an infeasible assignment as a solution. This was the
`diffn` bug. Do not assume idempotence: call `compute_domains` two times on random valid inputs, and make sure that
the second call changes nothing. A propagator that filters each variable one time from data that does not change is
idempotent.

### Optional declarations

Read a reference only when its row applies:

| Declaration            | Add it when                                                                   | Reference                   |
|------------------------|-------------------------------------------------------------------------------|-----------------------------|
| `is_vacuous_<name>`    | the parameters (and the domains) can make the constraint true for all values  | `references/vacuity.md`     |
| `get_state_<name>`     | the propagator needs scratch space, a hint between calls, or a state per node | `references/state-block.md` |
| `reports_changes=True` | many calls narrow nothing, so the engine must not do its write-back scan      | `references/state-block.md` |
| `guarded=True`         | many calls come from a change of a bound that cannot matter to the constraint | `references/state-block.md` |
| `explain_<name>`       | `LcgSolver` explains the propagator often, and the naive explanation is long  | `references/explain.md`     |

## 3. Register

In `nucs/propagators/propagators.py`, import the functions, and add the registration among the `ALG_*` lines, in
alphabetical order:

```python
ALG_<NAME> = register_propagator(get_triggers_min_max, get_complexity_linear, compute_domains_<name>)
```

The optional declarations are the other parameters. Each one that you do not give has its default value:

```python
ALG_<NAME> = register_propagator(
    get_triggers_<name>,
    get_complexity_<name>,
    compute_domains_<name>,
    is_vacuous_<name>,               # default is_never_vacuous: always post
    idempotent=False,                # default True: make sure that it is correct, see above
    get_state_fct=get_state_<name>,  # default: no state block, or the change report cell with reports_changes=True
    reports_changes=True,            # default False
    explain_fct=explain_<name>,      # default explain_naive: the bounds of all the variables, correct but long
    guarded=True,                    # default False
    local_guards=True,               # default False; implies guarded
)
```

The return value is an index into the registry lists and into `ALGORITHM_FLAGS`. Never write its value as a
literal. The registries are lists that `register_propagator` changes in place. Thus a module that imported them
before the registration also sees a propagator that is registered after the import.

## 4. Test

Make `tests/propagators/test_<name>.py` with the `PropagatorTest` pattern of `tests/propagators/test_abs_eq.py`. The
`write-tests` skill gives the format of the case table and the names.

```python
class TestName(PropagatorTest):
    @pytest.mark.parametrize(
        "domains,parameters,consistency_result,expected_domains",
        [
            ([(lo, hi), ...], [param, ...], PROP_CONSISTENCY, [[lo, hi], ...]),
        ],
    )
    def test_compute_domains(self, domains, parameters, consistency_result, expected_domains) -> None:
        self.assert_compute_domains(compute_domains_<name>, domains, parameters, consistency_result, expected_domains)
```

Give at least these cases: one that prunes, one that is inconsistent, one that is already at its fixpoint, and one
that is entailed if the propagator returns `PROP_ENTAILMENT`. Then make sure that the idempotence is correct:

- For an idempotent propagator, the expected domains of each case that prunes are a fixpoint. Thus
  `assert_compute_domains(fct, expected, parameters, status, expected)` must pass.
- For pairwise or cascading rules, add a brute-force soundness test. It calls
  `PropagatorTest.assert_sound_against_brute_force` on small random boxes, as
  `tests/propagators/test_lexleq.py::test_soundness_against_brute_force` does. The `write-tests` skill tells what the
  helper checks.

The references give the tests of a vacuity check, of a state block and of an explain function.

## 5. Document

Add `.. autofunction:: nucs.propagators.<name>_propagator.compute_domains_<name>` to
`docs/source/reference/reference_propagators.rst`, in alphabetical order.

## 6. Connect FlatZinc (only for a builtin)

- Add an entry to `BUILTINS` in `nucs/fzn/builtins.py`, with the name of the FlatZinc builtin as its key. Its handler
  takes `(model, args)`. It gets the arguments with `model.var_index_of`, `var_list_of`, `int_list_of` and
  `const_of`, and calls `model.problem.add_propagator(ALG_<NAME>, variables, parameters)`.
- Do not write a handler that only changes the propagator of another one. The factories at the top of `builtins.py`
  return a handler: `_variables(ALG_<NAME>)` when the arguments are the variables of the propagator, `_comparison`,
  `_equality`, `_linear`, `_linear_equality` and `_linear_inequality`. To use another propagator when an operand is a
  constant, test `model.constant_of(term)`: it is `None` for a variable.
- For a global that MiniZinc must keep native, and not decompose, add a predicate with no body under
  `nucs/fzn/share/minizinc/nucs/` (see `fzn_all_different_int.mzn`). The key of the `BUILTINS` entry is then the name
  of the predicate that this file declares.

## 7. Verify

```bash
./scripts/bash/style.sh
pytest tests/propagators/test_<name>.py
pytest tests/fzn  # only if you did step 6
```

Correct the errors and run the commands again until all pass. For a Numba error that you cannot read, run the test
again with `NUMBA_DISABLE_JIT=1`: the traceback then points to the real line. `tests/fzn/test_minizinc.py` runs the
*installed* `fzn-nucs` through MiniZinc. The development venv installs NuCS in editable mode, so it runs the working
tree. If it does not, install it again first: `uv pip install --no-deps -e .`.
