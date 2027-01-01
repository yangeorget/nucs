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
import logging

import pytest

from nucs.fzn.model import DEGREE_SELECTORS, build_model
from nucs.fzn.parser import Id, parse
from nucs.fzn.runner import run
from nucs.fzn.search_annotations import (
    _VAR_HEURISTICS,
    RESTART_POLICY_FREE_SEARCH,
    RESTART_POLICY_NEIGHBORHOOD,
    free_search_heuristics,
    neighborhood_of,
    restart_policy_of,
    search_heuristics,
    search_options,
    warm_start_values,
    warn_about_unsupported_annotations,
)
from nucs.heuristics.heuristics import (
    DOM_HEURISTIC_MAX_VALUE,
    DOM_HEURISTIC_MID_VALUE,
    DOM_HEURISTIC_MIN_VALUE,
    DOM_HEURISTIC_RANDOM_VALUE,
    DOM_HEURISTIC_SAVED_VALUE,
    DOM_HEURISTIC_SPLIT_HIGH,
    DOM_HEURISTIC_SPLIT_LOW,
    VAR_HEURISTIC_ACTIVITY,
    VAR_HEURISTIC_DOM_WDEG,
    VAR_HEURISTIC_FIRST_NOT_INSTANTIATED,
    VAR_HEURISTIC_LARGEST_MAXIMAL_VALUE,
    VAR_HEURISTIC_MAX_DEGREE,
    VAR_HEURISTIC_SMALLEST_DOMAIN,
    VAR_HEURISTIC_SMALLEST_DOMAIN_MAX_DEGREE,
    VAR_HEURISTIC_SMALLEST_MINIMAL_VALUE,
)
from nucs.solvers.restart_policies import (
    RESTART_CONSTANT,
    RESTART_GEOMETRIC,
    RESTART_LINEAR,
    RESTART_LUBY,
    RestartPolicy,
)
from nucs.solvers.searches import SEARCHES_DEFAULT
from tests.fzn.fzn_test import solve_fzn


class TestSearchAnnotations:
    def test_solve_fzn_seq_search_annotation(self) -> None:
        # seq_search nests the searches in an array: the parser accepts calls and the runner flattens them into one
        # order
        out = solve_fzn(
            "var 0..2: x :: output_var;\nvar bool: b :: output_var;\n"
            "constraint int_le(x, 1);\n"
            "solve :: seq_search(["
            "int_search([x], first_fail, indomain_min, complete), "
            "bool_search([b], input_order, indomain_max, complete)]) satisfy;"
        )
        assert "x = 0;" in out

    def test_build_model_search_heuristics_maps_int_search(self) -> None:
        # x is declared first (index 0), y second (index 1); int_search lists y before x
        model = build_model(
            parse(
                "var 0..3: x;\nvar 0..3: y;\nsolve :: int_search([y, x], first_fail, indomain_max, complete) satisfy;"
            )
        )
        result = search_heuristics(model)
        assert result
        assert len(result) == 1  # y and x cover every variable, so there is no trailing catch-all search
        assert result[0].var_heuristic == VAR_HEURISTIC_SMALLEST_DOMAIN
        assert result[0].dom_heuristic == DOM_HEURISTIC_MAX_VALUE
        assert result[0].decision_variables == [1, 0]  # search variables in annotation order (y, x)
        covered = [v for search in result for v in (search.decision_variables or [])]
        assert sorted(covered) == list(range(model.problem.domain_nb))  # every variable is branched

    @pytest.mark.parametrize(
        "selector,var_heuristic",
        [("occurrence", VAR_HEURISTIC_MAX_DEGREE), ("most_constrained", VAR_HEURISTIC_SMALLEST_DOMAIN_MAX_DEGREE)],
    )
    def test_build_model_search_heuristics_maps_degree_selectors(
        self, selector: str, var_heuristic: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        model = build_model(
            parse(f"var 0..3: x;\nsolve :: int_search([x], {selector}, indomain_min, complete) satisfy;")
        )
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.search_annotations"):
            result = search_heuristics(model)
        assert result[0].var_heuristic == var_heuristic
        assert caplog.text == ""

    @pytest.mark.parametrize(
        "selector,solution",
        [
            # y is in two constraints, x and z in one: occurrence and most_constrained branch on y first; input_order
            # and first_fail on x
            ("occurrence", ("x = 0;", "y = 1;", "z = 0;")),
            ("most_constrained", ("x = 0;", "y = 1;", "z = 0;")),
            ("input_order", ("x = 1;", "y = 0;", "z = 1;")),
            ("first_fail", ("x = 1;", "y = 0;", "z = 1;")),
        ],
    )
    def test_solve_fzn_degree_selectors(self, selector: str, solution: tuple[str, ...]) -> None:
        out = solve_fzn(
            "var 0..1: x :: output_var;\nvar 0..1: y :: output_var;\nvar 0..1: z :: output_var;\n"
            "constraint int_ne(y, x);\nconstraint int_ne(y, z);\n"
            f"solve :: int_search([x, y, z], {selector}, indomain_max, complete) satisfy;"
        )
        assert all(line in out for line in solution), out

    def test_solve_fzn_max_regret_is_input_order_on_intervals(self) -> None:
        # with VAR_HEURISTIC_MAX_REGRET, which reads a table of costs, the first solution changed from run to run
        streams = [
            solve_fzn(
                "var 0..3: x :: output_var;\nvar 1..2: y :: output_var;\nvar 0..5: z :: output_var;\n"
                "constraint int_ne(x, y);\nconstraint int_ne(y, z);\n"
                f"solve :: int_search([y, x, z], {selector}, indomain_max, complete) satisfy;",
                all_solutions=True,
            )
            for selector in ("max_regret", "input_order")
        ]
        assert streams[0] == streams[1]
        assert streams[0].startswith("x = 3;\ny = 2;\nz = 5;\n")

    @pytest.mark.parametrize("selector", _VAR_HEURISTICS)
    def test_solve_fzn_selectors_give_the_same_search_with_the_clauses_in_the_store(self, selector: str) -> None:
        # the degree of z comes from its clauses only: "occurrence" branched on p first when they were in the store
        text = "".join(f"var bool: {name} :: output_var;\n" for name in "pqwz") + (
            "constraint bool_clause([z, p], []);\nconstraint bool_clause([z, q], []);\n"
            "constraint bool_clause([z, q], [w]);\nconstraint int_lin_le([1, 1], [p, w], 1);\n"
            f"solve :: seq_search([bool_search([p, q, w, z], {selector}, indomain_min, complete)]) satisfy;"
        )
        streams = []
        for lcg in (False, True):  # the clauses as propagators, then in the store when the selector permits it
            out = io.StringIO()
            run(build_model(parse(text), lcg), out, lcg=True)
            streams.append(out.getvalue())
        assert streams[0] == streams[1]

    def test_build_model_for_lcg_stores_the_clauses_unless_a_selector_reads_the_degrees(self) -> None:
        text = "var bool: a;\nvar bool: b;\nconstraint bool_clause([a, b], []);\nsolve :: {} satisfy;"
        stored = [
            selector
            for selector in _VAR_HEURISTICS
            if build_model(parse(text.format(f"bool_search([a, b], {selector}, indomain_min, complete)")), True).clauses
        ]
        assert set(_VAR_HEURISTICS) - set(stored) == set(DEGREE_SELECTORS)

    @pytest.mark.parametrize("selector", DEGREE_SELECTORS)
    def test_build_model_for_the_free_search_ignores_the_selectors(self, selector: str) -> None:
        # the free search does not use the selectors: the clauses and the 0/1 variables of the circuit must be there
        text = (
            "var 1..3: x;\nvar 1..3: y;\nvar 1..3: z;\nvar bool: b;\nconstraint nucs_circuit([x, y, z], 1);\n"
            "constraint bool_clause([b], []);\n"
            "solve :: int_search([x, y, z], {}, indomain_min, complete) satisfy;"
        )
        model, expected = (
            build_model(parse(text.format(name)), lcg=True, free_search=True) for name in (selector, "input_order")
        )
        assert model.clauses == expected.clauses != []
        assert model.value_variables == expected.value_variables != []
        assert model.problem.propagator_nb == expected.problem.propagator_nb

    def test_build_model_search_heuristics_default_without_annotation(self) -> None:
        model = build_model(parse("var 0..3: x;\nsolve satisfy;"))
        assert search_heuristics(model) is SEARCHES_DEFAULT

    def test_build_model_search_heuristics_unknown_selectors_fall_back(self, caplog: pytest.LogCaptureFixture) -> None:
        """
        An unknown selector is replaced, with a warning.

        The solution stream does not show the change, so a model with afc_size_max solved as input_order looks slow; the
        warning prevents a wrong benchmark conclusion.
        """
        model = build_model(
            parse("var 0..3: x;\nsolve :: int_search([x], afc_size_max, outdomain_min, complete) satisfy;")
        )
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.search_annotations"):
            result = search_heuristics(model)
        assert result
        assert result[0].var_heuristic == VAR_HEURISTIC_FIRST_NOT_INSTANTIATED  # Gecode's afc_size_max is not in NuCS
        assert result[0].dom_heuristic == DOM_HEURISTIC_MIN_VALUE
        assert "afc_size_max" in caplog.text and "input_order" in caplog.text
        assert "outdomain_min" in caplog.text and "indomain_min" in caplog.text

    @pytest.mark.parametrize(
        "annotation,policy",
        [
            ("", RestartPolicy()),
            (":: restart_none", RestartPolicy()),
            (":: restart_luby(50)", RestartPolicy(RESTART_LUBY, 50)),
            (":: restart_geometric(1.5, 100)", RestartPolicy(RESTART_GEOMETRIC, 100, 1.5)),
            (":: restart_geometric(2, 100)", RestartPolicy(RESTART_GEOMETRIC, 100, 2.0)),  # an int base
            (":: restart_linear(10)", RestartPolicy(RESTART_LINEAR, 10)),
            (":: restart_constant(10)", RestartPolicy(RESTART_CONSTANT, 10)),
            # in a seq_search
            (":: seq_search([int_search([x], a, b, c), restart_luby(5)])", RestartPolicy(RESTART_LUBY, 5)),
            # the restart annotation comes before the search annotation, as MiniZinc writes them
            (
                ":: restart_luby(5) :: int_search([x], dom_w_deg, indomain_min, complete)",
                RestartPolicy(RESTART_LUBY, 5),
            ),
        ],
    )
    def test_restart_policy_of(self, annotation: str, policy: RestartPolicy) -> None:
        model = build_model(parse(f"var 0..3: x;\nsolve {annotation} satisfy;"))
        assert restart_policy_of(model) == policy

    @pytest.mark.parametrize(
        "annotation", [":: restart_luby(0)", ":: restart_geometric(0.5, 10)", ":: restart_fibonacci(3)"]
    )
    def test_restart_policy_of_falls_back_to_no_restart(
        self, annotation: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        model = build_model(parse(f"var 0..3: x;\nsolve {annotation} satisfy;"))
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.search_annotations"):
            assert restart_policy_of(model) == RestartPolicy()
        assert "without restarts" in caplog.text

    def test_restart_policy_of_takes_the_first_annotation(self, caplog: pytest.LogCaptureFixture) -> None:
        model = build_model(
            parse("var 0..3: x;\nsolve :: seq_search([restart_linear(7)]) :: restart_luby(5) satisfy;"),
        )
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.search_annotations"):
            assert restart_policy_of(model) == RestartPolicy(RESTART_LINEAR, 7)
        assert "Unused annotation restart_luby" in caplog.text

    @pytest.mark.parametrize(
        "annotations,unsupported",
        [
            # the objectives of goal_hierarchy were lost with no message; one warning for each name
            (":: goal_hierarchy([int_min_goal(x)]) :: goal_hierarchy([int_max_goal(x)])", ["goal_hierarchy"]),
            (":: seq_search([my_search([x], a), other, int_search([x], a, b, c)])", ["my_search", "other"]),
            # a name asks for nothing; the 5 models of connect (2021) use constraint_name("dummy") as an empty annotation
            (':: mzn_expression_name("my solve") :: constraint_name("a") :: expression_name("b")', []),
            (
                (
                    ":: seq_search([restart_none, warm_start_array([warm_start([x], [1])]), bool_search([], a, b, c)])"
                    " :: relax_and_reconstruct([x], 50) :: restart_luby(5) :: int_search([x], a, b, c)"
                ),
                [],
            ),
        ],
    )
    def test_warn_about_unsupported_annotations(
        self, annotations: str, unsupported: list[str], caplog: pytest.LogCaptureFixture
    ) -> None:
        model = build_model(parse(f"var 0..3: x;\nsolve {annotations} satisfy;"))
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.search_annotations"):
            warn_about_unsupported_annotations(model)
        assert [record.getMessage().split()[2] for record in caplog.records] == unsupported

    @pytest.mark.parametrize("free_search", [False, True])
    def test_solve_fzn_warns_about_an_unsupported_annotation(
        self, free_search: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        model = build_model(parse("var 0..3: x;\nsolve :: goal_hierarchy([int_min_goal(x)]) satisfy;"))
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.search_annotations"):
            run(model, io.StringIO(), free_search=free_search)
        assert "goal_hierarchy" in caplog.text

    def test_free_search_heuristics(self, caplog: pytest.LogCaptureFixture) -> None:
        # the annotated variables first (y, x), then z, all with dom/wdeg; the selectors are ignored, so afc_size_max
        # gives no warning
        model = build_model(
            parse(
                "var 0..3: x;\nvar 0..3: y;\nvar 0..3: z;\n"
                "solve :: seq_search([int_search([y], afc_size_max, indomain_max, complete),"
                " int_search([x, y], input_order, indomain_min, complete)]) satisfy;"
            )
        )
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.search_annotations"):
            searches = free_search_heuristics(model)
        assert caplog.text == ""
        x, y, z = (model.var_index_of(Id(name)) for name in "xyz")
        assert [list(s.decision_variables or []) for s in searches] == [[y, x], [z]]
        assert all(s.var_heuristic == VAR_HEURISTIC_DOM_WDEG for s in searches)

    def test_free_search_heuristics_lcg(self) -> None:
        # the same searches, with the activities and the saved values (design/lcg.md, 6.3)
        model = build_model(
            parse(
                "var 0..3: x;\nvar 0..3: y;\nvar 0..3: z;\n"
                "solve :: int_search([y, x], input_order, indomain_min, complete) satisfy;"
            )
        )
        searches = free_search_heuristics(model, lcg=True)
        x, y, z = (model.var_index_of(Id(name)) for name in "xyz")
        assert [list(s.decision_variables or []) for s in searches] == [[y, x], [z]]
        assert all(s.var_heuristic == VAR_HEURISTIC_ACTIVITY for s in searches)
        assert all(s.dom_heuristic == DOM_HEURISTIC_SAVED_VALUE for s in searches)

    @pytest.mark.parametrize("annotation,groups", [("", ["xyzu"]), (":: int_search([y], a, b, c)", ["y", "xzu"])])
    def test_free_search_heuristics_value_variables(self, annotation: str, groups: list[str]) -> None:
        # the 0/1 variables of the values of a circuit come last: with the others, a tie of the activities would give
        # them first, because their domains are the smallest ones
        text = (
            "var 1..3: x;\nvar 1..3: y;\nvar 1..3: z;\nvar 0..9: u;\nconstraint nucs_circuit([x, y, z], 1);\n"
            f"solve {annotation} satisfy;"
        )
        model = build_model(parse(text), lcg=True)
        searches = free_search_heuristics(model, lcg=True)
        expected = [[model.var_index_of(Id(name)) for name in group] for group in groups]
        assert [list(s.decision_variables or []) for s in searches] == [*expected, model.value_variables]
        assert len(model.value_variables) == 3  # the value 2 of x, y and z
        assert all(s.var_heuristic == VAR_HEURISTIC_ACTIVITY for s in searches)

    def test_warm_start_values(self) -> None:
        # on the solve item, in a seq_search and in a warm_start_array; a Boolean is 0 or 1, and the first value of a
        # variable stays
        model = build_model(
            parse(
                "var 0..9: a;\nvar 0..9: b;\nvar 0..9: c;\nvar bool: d;\n"
                "solve :: warm_start([a], [4]) :: seq_search([warm_start([b, a], [5, 6]),"
                " int_search([c], input_order, indomain_min, complete)])"
                " :: warm_start_array([warm_start([d], [true]), warm_start([c], [7])]) satisfy;"
            )
        )
        a, b, c, d = (model.var_index_of(Id(name)) for name in "abcd")
        assert warm_start_values(model) == {a: 4, b: 5, d: 1, c: 7}

    def test_build_model_search_heuristics_warm_start_on_the_solve_item_keeps_the_search_annotation(self) -> None:
        # a warm start is a hint: the int_search keeps b, and the warm phase takes only d, before the catch-all (e)
        model = build_model(
            parse(
                "var 0..3: a;\nvar 0..3: b;\nvar 0..3: c;\nvar 0..3: d;\nvar 0..3: e;\n"
                "solve :: warm_start([b, d], [2, 1]) :: int_search([a, b, c], first_fail, indomain_max, complete) satisfy;"
            )
        )
        a, b, c, d, e = (model.var_index_of(Id(name)) for name in "abcde")
        searches = search_heuristics(model)
        assert [list(s.decision_variables or []) for s in searches] == [[a, b, c], [d], [e]]
        assert [s.var_heuristic for s in searches[:2]] == [
            VAR_HEURISTIC_SMALLEST_DOMAIN,
            VAR_HEURISTIC_FIRST_NOT_INSTANTIATED,
        ]
        assert [s.dom_heuristic for s in searches[:2]] == [DOM_HEURISTIC_MAX_VALUE, DOM_HEURISTIC_SAVED_VALUE]

    def test_build_model_search_heuristics_warm_start_in_a_seq_search_keeps_its_place(self) -> None:
        model = build_model(
            parse(
                "var 0..3: a;\nvar 0..3: b;\nvar 0..3: c;\n"
                "solve :: seq_search([int_search([a], input_order, indomain_max, complete), warm_start([b], [2]),"
                " int_search([c], input_order, indomain_min, complete)]) satisfy;"
            )
        )
        a, b, c = (model.var_index_of(Id(name)) for name in "abc")
        searches = search_heuristics(model)
        assert [list(s.decision_variables or []) for s in searches] == [[a], [b], [c]]
        assert [s.dom_heuristic for s in searches] == [
            DOM_HEURISTIC_MAX_VALUE,
            DOM_HEURISTIC_SAVED_VALUE,
            DOM_HEURISTIC_MIN_VALUE,
        ]

    def test_free_search_heuristics_warm_start(self) -> None:
        # dom/wdeg takes the smallest value, so BacktrackSolver gets a first search that tries the saved values; the
        # searches of LcgSolver do not change
        model = build_model(
            parse(
                "var 0..3: x;\nvar 0..3: y;\nvar 0..3: z;\n"
                "solve :: warm_start([z, x], [1, 2]) :: int_search([y, x], input_order, indomain_min, complete) satisfy;"
            )
        )
        x, y, z = (model.var_index_of(Id(name)) for name in "xyz")
        searches = free_search_heuristics(model)
        assert [list(s.decision_variables or []) for s in searches] == [[z, x], [y]]
        assert searches[0].dom_heuristic == DOM_HEURISTIC_SAVED_VALUE
        assert searches[1].var_heuristic == VAR_HEURISTIC_DOM_WDEG
        lcg_searches = free_search_heuristics(model, lcg=True)
        assert [list(s.decision_variables or []) for s in lcg_searches] == [[y, x], [z]]

    @pytest.mark.parametrize("free_search,lcg", [(False, False), (True, True), (True, False)])
    def test_solve_fzn_warm_start_gives_the_first_solution(self, free_search: bool, lcg: bool) -> None:
        # without the warm start, each mode starts from another solution
        model = (
            "array [1..5] of var 0..9: x :: output_array([1..5]);\n"
            "constraint all_different_int(x);\nconstraint int_lin_eq([1, 1, 1, 1, 1], x, 25);\n"
            "solve{} satisfy;\n"
        )
        warm = " :: warm_start(x, [9, 7, 5, 3, 1])"

        def first_solution(annotation: str) -> str:
            out = io.StringIO()
            run(build_model(parse(model.format(annotation))), out, free_search=free_search, lcg=lcg)
            return out.getvalue().split("\n")[0]

        assert first_solution(warm) == "x = array1d(1..5, [9, 7, 5, 3, 1]);"
        assert first_solution("") != first_solution(warm)

    @pytest.mark.parametrize("free_search,lcg", [(False, False), (True, True), (True, False)])
    def test_solve_fzn_warm_start_with_a_constant(self, free_search: bool, lcg: bool) -> None:
        # a constant in a warm start adds a variable, so it must be read before the solver (the saved values were too
        # short with -f)
        out = io.StringIO()
        run(
            build_model(parse("var 0..9: a :: output_var;\nsolve :: warm_start([a, 7], [4, 7]) satisfy;")),
            out,
            free_search=free_search,
            lcg=lcg,
        )
        assert out.getvalue().startswith("a = 4;")

    def test_free_search_heuristics_without_annotation(self) -> None:
        model = build_model(parse("var 0..3: x;\nvar 0..3: y;\nsolve satisfy;"))
        searches = free_search_heuristics(model)
        assert len(searches) == 1
        assert sorted(searches[0].decision_variables or []) == list(range(model.problem.domain_nb))

    @pytest.mark.parametrize(
        "free_search,last_conflict,restart,lcg,expected",
        [
            # the fixed search: BacktrackSolver, no last-conflict, and the model's restart annotation (restart_luby(7))
            (False, None, None, None, (False, RestartPolicy(RESTART_LUBY, 7), False)),
            # the free search: its defaults, LcgSolver included, and the model's restart annotation is ignored
            (True, None, None, None, (True, RESTART_POLICY_FREE_SEARCH, True)),
            # what the command line gives wins, in both modes
            (True, False, RestartPolicy(), False, (False, RestartPolicy(), False)),
            (False, True, RestartPolicy(RESTART_LUBY, 50), True, (True, RestartPolicy(RESTART_LUBY, 50), True)),
        ],
    )
    def test_search_options(
        self,
        free_search: bool,
        last_conflict: bool | None,
        restart: RestartPolicy | None,
        lcg: bool | None,
        expected: tuple[bool, RestartPolicy, bool],
    ) -> None:
        model = build_model(parse("var 0..3: x;\nsolve :: restart_luby(7) satisfy;"))
        assert search_options(model, free_search, last_conflict, restart, lcg) == expected

    @pytest.mark.parametrize(
        "annotations,unused",
        [
            (":: relax_and_reconstruct([b, a], 70)", False),
            (":: seq_search([relax_and_reconstruct([b, a], 70)])", False),
            # the search uses one neighborhood only
            (":: relax_and_reconstruct([b, a], 70) :: relax_and_reconstruct([b], 50)", True),
        ],
    )
    def test_neighborhood_of(self, annotations: str, unused: bool, caplog: pytest.LogCaptureFixture) -> None:
        model = build_model(parse(f"var 0..3: a;\nvar 0..3: b;\nsolve {annotations} minimize a;"))
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.search_annotations"):
            neighborhood = neighborhood_of(model, seed=5)
        assert ("Unused annotation relax_and_reconstruct" in caplog.text) == unused
        assert neighborhood is not None
        assert list(neighborhood.variables) == [model.var_index_of(Id("b")), model.var_index_of(Id("a"))]
        assert (neighborhood.fix_percentage, neighborhood.seed) == (70, 5)

    @pytest.mark.parametrize("annotation", ["", ":: relax_and_reconstruct([a], 150)", ":: relax_and_reconstruct([a])"])
    def test_neighborhood_of_none(self, annotation: str, caplog: pytest.LogCaptureFixture) -> None:
        # no annotation, a percentage above 100, a missing percentage: no neighborhood, and a warning for the last two
        model = build_model(parse(f"var 0..3: a;\nsolve {annotation} minimize a;"))
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.search_annotations"):
            assert neighborhood_of(model) is None
        assert ("relax_and_reconstruct" in caplog.text or "fix percentage" in caplog.text) == (annotation != "")

    @pytest.mark.parametrize(
        "annotations,free_search,expected",
        [
            # a neighborhood acts only at the restarts: without a restart annotation, the search restarts
            (":: relax_and_reconstruct([a], 70)", False, RESTART_POLICY_NEIGHBORHOOD),
            (":: relax_and_reconstruct([a], 70) :: restart_constant(10)", False, RestartPolicy(RESTART_CONSTANT, 10)),
            # the model asks for no restart: it gets none
            (":: relax_and_reconstruct([a], 70) :: restart_none", False, RestartPolicy()),
            # in an array, the parser gives restart_none as an identifier
            (":: relax_and_reconstruct([a], 70) :: seq_search([restart_none])", False, RestartPolicy()),
            (":: seq_search([relax_and_reconstruct([a], 70)])", False, RESTART_POLICY_NEIGHBORHOOD),
            ("", False, RestartPolicy()),
            (":: relax_and_reconstruct([a], 70)", True, RESTART_POLICY_FREE_SEARCH),
        ],
    )
    def test_search_options_restart_of_a_neighborhood(
        self, annotations: str, free_search: bool, expected: RestartPolicy
    ) -> None:
        model = build_model(parse(f"var 0..3: a;\nsolve {annotations} minimize a;"))
        assert search_options(model, free_search, None, None, None)[1] == expected

    @pytest.mark.parametrize("lcg", [False, True])
    def test_solve_fzn_relax_and_reconstruct(self, lcg: bool, caplog: pytest.LogCaptureFixture) -> None:
        # the LNS proves the optimum of a small model, with each solver
        fzn = "\n".join(
            [
                *(f"var 1..6: x{i} :: output_var;" for i in range(4)),
                "var 0..100: obj :: output_var;",
                "constraint fzn_all_different_int([x0, x1, x2, x3]);",
                "constraint int_lin_eq([1, 2, 3, 4, -1], [x0, x1, x2, x3, obj], 0);",
                (
                    "solve :: int_search([x0, x1, x2, x3], input_order, indomain_max, complete) "
                    ":: restart_luby(5) :: relax_and_reconstruct([x0, x1, x2, x3], 50) minimize obj;"
                ),
            ]
        )
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.runner"):
            out = solve_fzn(fzn, lcg=lcg)
        assert "obj = 20;" in out  # 4 * 1 + 3 * 2 + 2 * 3 + 1 * 4
        assert "==========" in out
        assert "relax_and_reconstruct" not in caplog.text  # no warning

    def test_build_model_search_heuristics_dom_w_deg(self, caplog: pytest.LogCaptureFixture) -> None:
        model = build_model(parse("var 0..3: x;\nsolve :: int_search([x], dom_w_deg, indomain_min, complete) satisfy;"))
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.search_annotations"):
            result = search_heuristics(model)
        assert result
        assert result[0].var_heuristic == VAR_HEURISTIC_DOM_WDEG
        assert caplog.text == ""

    @pytest.mark.parametrize(
        "selector,dom_heuristic",
        [
            ("indomain_median", DOM_HEURISTIC_MID_VALUE),
            # the same choices on an interval
            ("indomain", DOM_HEURISTIC_MIN_VALUE),
            ("indomain_middle", DOM_HEURISTIC_MID_VALUE),
            ("indomain_interval", DOM_HEURISTIC_SPLIT_LOW),
        ],
    )
    def test_build_model_search_heuristics_does_not_warn_about_a_supported_selector(
        self, selector: str, dom_heuristic: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        model = build_model(parse(f"var 0..3: x;\nsolve :: int_search([x], first_fail, {selector}, complete) satisfy;"))
        with caplog.at_level(logging.WARNING, logger="nucs.fzn.search_annotations"):
            result = search_heuristics(model)
        assert result
        assert result[0].dom_heuristic == dom_heuristic
        assert caplog.text == ""

    def test_build_model_search_heuristics_maps_indomain_random(self) -> None:
        model = build_model(
            parse("var 0..3: x;\nsolve :: int_search([x], input_order, indomain_random, complete) satisfy;")
        )
        result = search_heuristics(model)
        assert result
        assert result[0].dom_heuristic == DOM_HEURISTIC_RANDOM_VALUE

    def test_build_model_search_heuristics_maps_smallest_and_largest(self) -> None:
        smallest = build_model(
            parse("var 0..3: x;\nsolve :: int_search([x], smallest, indomain_min, complete) satisfy;")
        )
        result = search_heuristics(smallest)
        assert result
        assert result[0].var_heuristic == VAR_HEURISTIC_SMALLEST_MINIMAL_VALUE
        largest = build_model(parse("var 0..3: x;\nsolve :: int_search([x], largest, indomain_min, complete) satisfy;"))
        result = search_heuristics(largest)
        assert result
        assert result[0].var_heuristic == VAR_HEURISTIC_LARGEST_MAXIMAL_VALUE

    def test_solve_fzn_search_annotation_value_heuristic_changes_first_solution(self) -> None:
        out = solve_fzn(
            "var 0..2: x :: output_var;\nsolve :: int_search([x], input_order, indomain_max, complete) satisfy;"
        )
        assert "x = 2;" in out  # indomain_max takes the largest value first
        assert "x = 0;" in solve_fzn("var 0..2: x :: output_var;\nsolve satisfy;")  # default is min

    def test_build_model_search_heuristics_maps_reverse_split(self) -> None:
        model = build_model(
            parse("var 0..3: x;\nsolve :: int_search([x], input_order, indomain_reverse_split, complete) satisfy;")
        )
        result = search_heuristics(model)
        assert result
        assert result[0].dom_heuristic == DOM_HEURISTIC_SPLIT_HIGH

    def test_build_model_search_heuristics_seq_search_keeps_groups_and_appends_catch_all(self) -> None:
        # seq_search becomes one Search per nested search (each with its own selectors), plus a catch-all
        model = build_model(
            parse(
                "var 0..3: a;\nvar 0..3: b;\nvar 0..3: c;\n"
                "solve :: seq_search(["
                "int_search([b], input_order, indomain_max, complete),"
                "int_search([a], first_fail, indomain_min, complete)"
                "]) satisfy;"
            )
        )
        result = search_heuristics(model)
        assert result is not None
        assert len(result) == 3  # the two nested searches and a catch-all for c
        assert result[0].decision_variables == [1]  # b
        assert result[0].var_heuristic == VAR_HEURISTIC_FIRST_NOT_INSTANTIATED
        assert result[0].dom_heuristic == DOM_HEURISTIC_MAX_VALUE
        assert result[1].decision_variables == [0]  # a
        assert result[1].var_heuristic == VAR_HEURISTIC_SMALLEST_DOMAIN
        assert result[1].dom_heuristic == DOM_HEURISTIC_MIN_VALUE
        assert result[2].decision_variables == [2]  # c, the remaining variable, with the defaults
        assert result[2].var_heuristic == VAR_HEURISTIC_FIRST_NOT_INSTANTIATED
        assert result[2].dom_heuristic == DOM_HEURISTIC_MIN_VALUE

    def test_build_model_search_heuristics_reads_each_search_of_the_solve_item(self) -> None:
        # two annotations give the searches of a seq_search of the two, as in Gecode and Chuffed; the second one was
        # dropped. A warm start between them stays a hint, after the searches.
        searches = [
            "int_search([a], first_fail, indomain_max, complete)",
            "int_search([a, b], input_order, indomain_max, complete)",
        ]
        text = "var 0..3: a;\nvar 0..3: b;\nvar 0..3: c;\nvar 0..3: d;\nsolve {} satisfy;"
        hint = "warm_start([c], [2])"
        separate, nested = (
            search_heuristics(build_model(parse(text.format(annotations))))
            for annotations in (
                f":: {searches[0]} :: {hint} :: {searches[1]}",
                ":: seq_search([" + ", ".join([*searches, hint]) + "])",
            )
        )
        assert [s.decision_variables for s in separate] == [[0], [1], [2], [3]]
        for attribute in ("decision_variables", "var_heuristic", "dom_heuristic"):
            assert [getattr(s, attribute) for s in separate] == [getattr(s, attribute) for s in nested]

    def test_build_model_search_heuristics_flattens_nested_seq_search(self) -> None:
        # MiniZinc nests a seq_search for set_search: the nested searches must be flattened in order, not dropped
        model = build_model(
            parse(
                "var 0..3: a;\nvar 0..3: b;\n"
                "solve :: seq_search(["
                "int_search([a], input_order, indomain_max, complete),"
                "seq_search([int_search([b], first_fail, indomain_min, complete)])"
                "]) satisfy;"
            )
        )
        result = search_heuristics(model)
        assert result is not None
        assert len(result) == 2  # a and b cover every variable, so no catch-all
        assert result[0].decision_variables == [0]  # a
        assert result[0].dom_heuristic == DOM_HEURISTIC_MAX_VALUE
        assert result[1].decision_variables == [1]  # b, lifted out of the nested seq_search
        assert result[1].var_heuristic == VAR_HEURISTIC_SMALLEST_DOMAIN
        assert result[1].dom_heuristic == DOM_HEURISTIC_MIN_VALUE

    def test_solve_fzn_search_annotation_reverse_split_takes_upper_half_first(self) -> None:
        out = solve_fzn(
            "var 0..3: x :: output_var;\n"
            "solve :: int_search([x], input_order, indomain_reverse_split, complete) satisfy;"
        )
        assert "x = 3;" in out  # reverse split explores the upper half first
