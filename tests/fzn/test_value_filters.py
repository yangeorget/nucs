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
import random

import pytest

from nucs.fzn import value_filters
from nucs.fzn.model import FznModel, build_model
from nucs.fzn.parser import parse
from nucs.fzn.search_annotations import search_heuristics
from nucs.propagators.propagators import ALG_ALLDIFFERENT_VALUES, ALG_EQ_IMP
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.statistics import STATS_IDX_SOLVER_CHOICE_NB

DECLARATIONS = "var 1..3: x;\nvar 1..3: y;\nvar 1..3: z;\nvar 0..9: t;\n"
ELEMENT = "constraint array_var_int_element(x, [5, t, 7], t);\n"


class TestValueFilters:
    @pytest.mark.parametrize("lcg", [False, True])
    @pytest.mark.parametrize(
        "constraints,filter_nb,link_nb",
        [
            ("constraint fzn_all_different_int([x, y, z]):: domain;\n" + ELEMENT, (1, 1), 3),
            # no annotation, or another one
            ("constraint fzn_all_different_int([x, y, z]);\n" + ELEMENT, (0, 0), 0),
            ("constraint fzn_all_different_int([x, y, z]):: bounds;\n" + ELEMENT, (0, 0), 0),
            # with BacktrackSolver, an element must use a variable of the constraint
            ("constraint fzn_all_different_int([x, y, z]):: domain;\n", (0, 1), 0),
            ("constraint fzn_all_different_int([y, z]):: domain;\n" + ELEMENT, (0, 1), 0),
            # the two sides of an inverse, or only the first one when the clauses link the other one
            ("constraint nucs_inverse([x, y], [z, t], 1, 1):: domain;\n" + ELEMENT, (2, 1), 2),
            # an array that is its own inverse, and the same variables in an all_different
            (
                "constraint nucs_inverse([x, y, z], [x, y, z], 1, 1):: domain;\n"
                "constraint fzn_all_different_int([x, y, z]):: domain;\n" + ELEMENT,
                (1, 1),
                3,
            ),
        ],
    )
    def test_which_constraints(self, constraints: str, filter_nb: tuple[int, int], link_nb: int, lcg: bool) -> None:
        model = build_model(parse(DECLARATIONS + constraints + "solve satisfy;\n"), lcg=lcg)
        algorithms = [algorithm for _, algorithm, _ in model.problem.propagators]
        assert algorithms.count(ALG_ALLDIFFERENT_VALUES) == filter_nb[lcg]
        assert algorithms.count(ALG_EQ_IMP) == link_nb

    @pytest.mark.parametrize("lcg", [False, True])
    @pytest.mark.parametrize(
        "constraint,limit",
        [("fzn_all_different_int([x, y, z])", 9), ("nucs_inverse([x, y], [z, t], 1, 1)", 20)],  # t has 10 values
    )
    def test_no_filter_above_the_limit(
        self, constraint: str, limit: int, lcg: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # a large filter takes seconds to build, and the time limit of the solve does not stop it
        text = f"{DECLARATIONS}constraint {constraint}:: domain;\n{ELEMENT}solve satisfy;\n"
        for max_entry_nb in (limit, limit - 1):
            monkeypatch.setattr(value_filters, "MAX_ENTRY_NB", max_entry_nb)
            algorithms = [algorithm for _, algorithm, _ in build_model(parse(text), lcg=lcg).problem.propagators]
            assert (ALG_ALLDIFFERENT_VALUES in algorithms) == (max_entry_nb == limit)
            assert (ALG_EQ_IMP in algorithms) == (max_entry_nb == limit)

    def test_shared_entries(self) -> None:
        # x = 2 and z = 1 are the same pair, so they have the same 0/1 variable; y and t have no value 3 left
        text = "constraint nucs_inverse([x, y], [z, t], 1, 1):: domain;\n" + ELEMENT
        model = build_model(parse(DECLARATIONS + text + "solve satisfy;\n"))
        (left, _, left_values), (right, _, right_values) = filters_of(model)
        assert left_values == right_values == [1, 2]
        (x, y, x1, x2, y1, y2), (z, t, z1, z2, t1, t2) = left, right
        assert (x1, x2, y1, y2) == (z1, t1, z2, t2)
        assert len({x, y, z, t, x1, x2, y1, y2}) == 8

    @pytest.mark.parametrize("lcg", [False, True])
    def test_a_value_inside_a_domain_is_removed(self, lcg: bool) -> None:
        # u and v take 1 and 3, so x is not 3, and t is 5 or 7, not 9. So t >= 6 gives x = 4 with no choice, and the only
        # choice is between the values of u. Without the filter, x = 3 needs a choice too
        text = (
            "var 2..4: x;\nvar {1,3}: u;\nvar {1,3}: v;\nvar 6..9: t;\n"
            "constraint fzn_all_different_int([u, v, x]):: domain;\n"
            "constraint array_var_int_element(x, [0, 5, 9, 7], t);\nsolve satisfy;\n"
        )
        for statements, choice_nb in ((text, 1), (text.replace(":: domain", ""), 2)):
            model = build_model(parse(statements), lcg=lcg)
            solver = LcgSolver(model.problem, clauses=model.clauses) if lcg else BacktrackSolver(model.problem)
            assert sorted(solution.tolist()[:4] for solution in solver.find_all()) == [[4, 1, 3, 7], [4, 3, 1, 7]]
            assert solver.statistics[STATS_IDX_SOLVER_CHOICE_NB] == choice_nb

    @pytest.mark.parametrize("lcg", [False, True])
    def test_find_all_with_and_without_the_annotation(self, lcg: bool) -> None:
        filter_nb = 0
        for seed in range(300):
            text = random_text(random.Random(seed))
            expected = build_model(parse(text.replace(":: domain", "")))
            variable_nb = expected.problem.domain_nb
            solutions = sorted(solution.tolist() for solution in BacktrackSolver(expected.problem).find_all())
            model = build_model(parse(text), lcg=lcg)
            filter_nb += len(filters_of(model)) > 0
            if lcg:
                searches = search_heuristics(model)
                found = LcgSolver(model.problem, searches=searches, debug=True, clauses=model.clauses).find_all()
            else:
                found = BacktrackSolver(model.problem).find_all()
            # the 0/1 variables come after the variables of the model, and do not make a solution twice
            assert sorted(solution.tolist()[:variable_nb] for solution in found) == solutions, f"{seed}:\n{text}"
        assert filter_nb > 200


def filters_of(model: FznModel) -> list[tuple[list[int], int, list[int]]]:
    return [propagator for propagator in model.problem.propagators if propagator[1] == ALG_ALLDIFFERENT_VALUES]


def random_text(rng: random.Random) -> str:
    """
    Returns a random model with all_differents and inverses that ask for domain consistency, and with an element.
    """
    names = [f"x{i}" for i in range(rng.randint(3, 5))]
    lines = ["var 0..3: t;"]
    for name in names:
        values = range(len(names) + 2)
        lines.append(f"var {{{','.join(map(str, sorted(rng.sample(values, rng.randint(2, len(values))))))}}}: {name};")
    for _ in range(rng.randint(1, 2)):
        if rng.random() < 0.5:
            terms = rng.sample(names, rng.randint(2, len(names))) + rng.choice([[], ["2"]])
            lines.append(f"constraint fzn_all_different_int([{','.join(terms)}]):: domain;")
        else:
            # two halves, or an array that is its own inverse; an array can be in two inverses
            order = rng.sample(names, len(names))
            half = len(names) // 2
            f, invf = rng.choice([(order[:half], order[half : 2 * half]), (order, order)])
            offsets = f"{rng.randint(0, 1)}, {rng.randint(0, 1)}" if f != invf else "1, 1"
            lines.append(f"constraint nucs_inverse([{','.join(f)}], [{','.join(invf)}], {offsets}):: domain;")
    elements = [rng.choice([*names, "t", "0", "1", "3"]) for _ in range(rng.randint(2, 5))]
    lines.append(f"constraint array_var_int_element({rng.choice(names)}, [{','.join(elements)}], t);")
    return "\n".join([*lines, "solve satisfy;"]) + "\n"
