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
import pytest

from nucs.fzn.errors import FznParseError, FznUnsupportedError
from nucs.fzn.parser import (
    Ann,
    ArrayAccess,
    ArrayDecl,
    Constraint,
    Id,
    ParDecl,
    Parser,
    Range,
    SetLit,
    Solve,
    VarDecl,
    parse,
    tokenize,
)


class TestParser:
    def test_parse_par_decls(self) -> None:
        statements = parse("int: n = 3;\nbool: b = true;\narray [1..3] of int: A = [1, -2, 3];")
        assert statements[0] == ParDecl("n", 3)
        assert statements[1] == ParDecl("b", True)
        # a parameter array is parsed as a (non-var) ArrayDecl, resolved to a constant list by the model
        assert statements[2] == ArrayDecl("A", [1, -2, 3], [], False, None, None, 3)

    def test_parse_array_access_in_constraint(self) -> None:
        statements = parse("constraint int_eq(s[1], s[2]);")
        assert statements[0] == Constraint("int_eq", [ArrayAccess("s", 1), ArrayAccess("s", 2)], [])

    def test_parse_var_array_without_definition_keeps_size(self) -> None:
        statements = parse("array [1..2] of var 0..2: s;")
        assert statements[0] == ArrayDecl("s", [], [], True, 0, 2, 2)

    def test_parse_var_decls_domains(self) -> None:
        statements = parse("var 1..4: x;\nvar bool: b;\nvar int: y;\nvar {1, 2, 3}: z;")
        assert statements[0] == VarDecl("x", 1, 4, [], None)
        assert statements[1] == VarDecl("b", 0, 1, [], None, True)
        y, z = statements[2], statements[3]
        assert isinstance(y, VarDecl) and isinstance(z, VarDecl)
        assert y.lo < 0 < y.hi  # unbounded int falls back to a wide interval
        assert (z.lo, z.hi) == (1, 3)

    def test_parse_var_decl_alias_and_output(self) -> None:
        (decl,) = parse("var 0..9: x :: output_var = y;")
        assert isinstance(decl, VarDecl)
        assert decl.rhs == Id("y")
        assert decl.annotations[0].name == "output_var"

    def test_parse_var_array_decl(self) -> None:
        (decl,) = parse("array [1..3] of var 0..2: q :: output_array([1..3]) = [a, b, c];")
        assert isinstance(decl, ArrayDecl)
        assert decl.is_var and (decl.lo, decl.hi) == (0, 2)
        assert decl.elems == [Id("a"), Id("b"), Id("c")]
        assert decl.annotations[0].name == "output_array"
        index_set = decl.annotations[0].args[0]
        assert isinstance(index_set, list) and index_set[0] == Range(1, 3)

    def test_parse_constraint_and_solve(self) -> None:
        statements = parse("constraint int_lin_eq([1, 1], [x, y], 5);\nsolve minimize x;")
        cons = statements[0]
        assert isinstance(cons, Constraint)
        assert cons.name == "int_lin_eq"
        assert cons.args == [[1, 1], [Id("x"), Id("y")], 5]
        assert statements[1] == Solve("minimize", Id("x"))

    def test_parse_satisfy_and_comments(self) -> None:
        (solve,) = parse("% a comment\nsolve satisfy; % trailing\n")
        assert solve == Solve("satisfy", None)

    def test_parse_solve_search_annotation_is_kept(self) -> None:
        (solve,) = parse("solve :: int_search([x, y], first_fail, indomain_max, complete) satisfy;")
        assert isinstance(solve, Solve) and solve.kind == "satisfy"
        annotation = solve.annotations[0]
        assert annotation.name == "int_search"
        assert annotation.args == [[Id("x"), Id("y")], Id("first_fail"), Id("indomain_max"), Id("complete")]

    def test_parse_predicate_ignored(self) -> None:
        statements = parse("predicate foo(var int: x);\nsolve satisfy;")
        assert statements == [Solve("satisfy", None)]

    def test_parse_unsupported_float(self) -> None:
        with pytest.raises(FznUnsupportedError):
            parse("var float: x;")

    @pytest.mark.parametrize(
        "text",
        [
            "var 0.0..10.0: x;",  # float domain
            "constraint float_lt(1.0, x);",  # float literal in a constraint
            "float: p = -2.5;",  # negative float parameter
            "var -1e+30..1e+30: x;",  # exponent form, as emitted for unbounded float bounds
        ],
    )
    def test_parse_unsupported_float_literal(self, text: str) -> None:
        # the tokenizer runs first, so a float must be a type error, not an unexpected '.'
        with pytest.raises(FznUnsupportedError) as exc:
            parse(text)
        assert "float literal" in str(exc.value)

    def test_parse_float_rejection_keeps_range_punctuation(self) -> None:
        # '.' only starts a float when a digit follows, so 'lo..hi' must still parse
        statements = parse("array [1..3] of var -10..-1: a;")
        assert statements[0] == ArrayDecl("a", [], [], True, -10, -1, 3)

    def test_parse_float_in_an_annotation(self) -> None:
        # an annotation can take a float, such as the base of restart_geometric; the model still has no float
        solve = parse("solve :: restart_geometric(1.5, 100) :: seq_search([foo(-2.5e1)]) satisfy;")[0]
        assert isinstance(solve, Solve)
        assert solve.annotations[0].args == [1.5, 100]
        assert solve.annotations[1].args == [[Ann("foo", [-25.0])]]

    def test_parse_float_after_an_annotation_is_rejected(self) -> None:
        # the annotation ends at its closing parenthesis, and a float after it is outside it
        with pytest.raises(FznUnsupportedError) as exc:
            parse("var 0..3: x :: foo(1.5);\nconstraint float_lt(1.0, x);")
        assert "float literal '1.0'" in str(exc.value)

    def test_parse_unsupported_set_domain_hints_at_variable_bounded_comprehension(self) -> None:
        # a var set usually comes from a comprehension over a variable range; the error must name this cause
        with pytest.raises(FznUnsupportedError) as exc:
            parse("var set of 1..5: s;")
        message = str(exc.value)
        assert "no set variables" in message
        assert "variable-bounded range" in message
        assert "bool2int" in message

    def test_parse_non_contiguous_set_domain(self) -> None:
        # a non-contiguous domain is kept as its interval plus the explicit list of allowed values
        (decl,) = parse("var {1, 3, 5}: x;")
        assert isinstance(decl, VarDecl)
        assert (decl.lo, decl.hi) == (1, 5)
        assert decl.values == [1, 3, 5]

    def test_parse_set_literal_term(self) -> None:
        (cons,) = parse("constraint set_in(x, {1, 3, 5});")
        assert isinstance(cons, Constraint)
        assert cons.name == "set_in"
        assert cons.args == [Id("x"), SetLit([1, 3, 5])]

    def test_parse_truncated_input_raises_a_parse_error(self) -> None:
        # the text cut after each token gives statements or a parse error: "var" alone raised a TypeError
        text = (
            "predicate q(var int: a); int: n = 3; array [1..2] of int: p = [1, -2];"
            "var bool: b; var 0..9: x :: output_var = 4; var {1, 3}: y; array [1..2] of var int: z = [x, y];"
            "constraint int_le(z[1], 2..3) :: domain; solve :: int_search(z, first_fail) minimize x;"
        )
        tokens = tokenize(text)
        complete = []
        for end in range(len(tokens) + 1):
            try:
                Parser(tokens[:end]).parse()
                complete.append(end)
            except FznParseError:
                pass
        # the parser accepts only a text that ends after a statement
        assert complete == [0] + [end for end, token in enumerate(tokens, 1) if token == ("PUNCT", ";")]
        with pytest.raises(FznParseError, match="unexpected end of input"):
            parse("var")
