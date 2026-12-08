# Vacuity: `is_vacuous_<name>`

A constraint is vacuous when no assignment that its domains allow can violate it. A propagator for such a constraint
only costs time. This is frequent in FlatZinc, where a model can give a global capacities that do not constrain it.

```python
def is_vacuous_<name>(n: int, parameters: Sequence[int], domains: Sequence[tuple[int, int]]) -> bool:
    # plain Python, called one time for each add_propagator: sum, all and comprehensions are permitted
    # True only when no assignment that `domains` allows can violate the constraint
```

`Problem.add_propagator` calls it before it posts the propagator. When it returns True, the propagator is not
posted: it has no calls, no trigger entries and no slot in the propagator arrays, and `problem.propagator_nb` does
not count it.

## Rules

- **A wrong True removes a constraint, and nothing tells you.** The solver then gives solutions that violate it.
  Prove the claim in the docstring. Do not only identify a special case.
- **The domains are the domains at the time of the post.** Domains only become smaller during the search. Thus a
  property of these domains stays true during all the search, and the check can use them, not only the parameters.
  `is_vacuous_regular` needs them: an automaton that accepts all words still removes the values that are not in its
  alphabet. Thus it is vacuous only when each domain is already in that alphabet.
- **Vacuity is a property of the constraint, not of the filtering.** "This call prunes nothing" is not vacuity.
  `PROP_ENTAILMENT` is the equivalent at run time, and each call decides it. Vacuity is decided one time, at the
  post.
- **Put first the cheap tests that are most frequently false.** `is_vacuous_gcc` examines the upper capacities
  before the lower capacities, because then it stops early on a constraint that is not vacuous.

Examples: `is_vacuous_cumulative` and `is_vacuous_gcc` use only the parameters. `is_vacuous_regular` uses the
parameters and the domains.

## Tests

Write three tests. The third test is the one that finds a wrong claim.

1. **A vacuous case is not posted.** `is_vacuous_<name>(...)` is True, and `problem.propagator_nb == 0` after
   `add_propagator`. Include the limit case, where the constraint only just stops constraining.
2. **A case that constrains is posted.** Make it one parameter away from the vacuous case, so that the test checks
   the limit, not only the direction. `tests/propagators/test_gcc.py` has these two tests.
3. **The removal keeps the same solutions.** Make the same problem two times: one time with `add_propagator`, which
   does not post the propagator, and one time with no check. Then make sure that the two problems have exactly the
   same solutions. `tests/propagators/test_cumulative.py` and `test_regular.py` do this:

   ```python
   bypassed.propagators.append((list(variables), ALG_<NAME>, list(parameters)))
   bypassed.propagator_nb += 1
   ```
