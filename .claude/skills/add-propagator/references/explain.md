# Explain function (for LcgSolver)

`LcgSolver` learns a clause from each failure. To learn it, it asks the propagators why they set a bound, or why
they failed: this is the explanation. `design/lcg.md` tells how the solver uses it
([4.3](../../../../design/lcg.md#43-explanations)) and gives the idea of each explain function that exists
([Part 5](../../../../design/lcg.md#part-5--explanations-propagator-by-propagator)).

## When to write one

A propagator with no explain function gets `explain_naive` (`nucs/propagators/explanations.py`): the bounds of all
its variables. It is correct for each sound propagator, so a new propagator does not need an explain function to
work with `LcgSolver`. It is only long, and long explanations make long learned clauses, which propagate less and
cost more.

Write `explain_<name>` when the propagator is frequent in the models that `LcgSolver` solves. `fzn-nucs --lcg -s`
prints `LCG_PROPAGATOR_EXPLANATION_NB_<NAME>`, the number of explanations of each propagator. A propagator that gives
a large share of the explanations of a model is a good candidate. Predict the gain from the explanations for each
conflict, not from the calls.

## The contract

```python
@njit(cache=True)
def explain_<name>(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    # write the rows [EXPLAIN_VAR_IDX, EXPLAIN_SIDE, EXPLAIN_VALUE] of the explanation into out; return their number
```

- `domains` are the bounds that the call **read**, not the bounds after it. `var_idx`, `side` and `value` give the
  literal to explain: `[x >= value]` for `DOMAIN_MIN`, `[x <= value]` for `DOMAIN_MAX`, on the variable at index
  `var_idx` of the propagator. `var_idx == -1` asks for the explanation of a failure.
- A row is a literal on a variable of the propagator, as an index. `out` has `2 * n` rows: at most one row for each
  bound of each variable. `write_literal` writes one row.
- The literals of the explanation must be true in `domains`.
- They must be sufficient: in each state inside the box of these literals, the constraint forces the literal, or has
  no solution for a failure.
- The analysis can ask for a weaker literal than the call set: `[x >= 4]` when the call set `[x >= 6]`. Explain the
  literal that you get, not the bound that the call wrote. A weaker literal often has a shorter explanation.
- When the propagator has a variable more than once, `var_idx` is the copy that the call narrowed. Use the role of
  that copy in the constraint.
- When the propagator has a variable more than once, its copies can disagree after a call that did not fail. The engine
  then asks for a failure (`var_idx == -1`) that `domains` do not show. Test for a failure in `domains`, and return
  `explain_naive` when there is none, as `explain_add_c_eq` does. An explanation with no row says that the model has no
  solution, and the search stops with a wrong `UNSATISFIABLE`.
- The function does not get the state block. If it runs the logic of the propagator, it uses a scratch copy.

## The trap: a loop inside one call

A propagator that loops to its own fixpoint in one call (see
[Decide idempotence](../SKILL.md#decide-idempotence-for-each-propagator)) can set a bound from a bound that
the same call set before. The explanation can use only the bounds that the call read, so a rule that names the
intermediate bound is wrong. Two correct ways:

- **Explain by deletion**, with the propagator as the test: start from the box that the call read, widen each bound
  in turn to `INT32_MIN` or `INT32_MAX`, and keep it widened when the propagator, run on the box, still forces the
  literal. The bounds that are left are the explanation. `explain_by_deletion` (`explanations.py`) does it: give it
  `compute_domains_<name>` and a scratch state block, as `explain_mul_eq` does. It is short and always correct, but each
  explanation runs the propagator `2 * n` times.
- **Detect the case and give all the bounds**, as `linear_eq_c` does when its loop used a bound that the call
  changed.

`disjunctive` and `circuit_chains` use rules for the usual cases, and deletion for a literal that only the chain of
their rules in one call gives.

## Register and test

Give the function to `register_propagator` with `explain_fct=explain_<name>`.

In `tests/propagators/test_<name>.py`, `PropagatorTest` has three checks:

- `assert_sound_against_brute_force` checks the explanation of each call that it makes, against the solutions of the
  box, so a soundness test also tests the explain function.
- `assert_explanations_against_brute_force` calls the propagator on each sub-box of a small root box and checks each
  explanation. It finds an explanation that is too short: a solution of the root box that the explanation lets in.
- `assert_explain` holds the explanation of one literal to the rows that a rule gives. It finds an explanation that
  is too long, such as the naive one.

Make sure that the tests fail on a broken version: remove one literal from a rule, run the tests, and restore the
code. A wrong explanation gives a wrong learned clause, and a wrong learned clause removes solutions with no sign.
`LcgSolver(problem, debug=True)` also checks each explanation during a search.
