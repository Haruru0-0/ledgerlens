import pytest

from ledgerlens.agent.calc import CalcError, evaluate


def test_growth_rate():
    assert evaluate("(394328 - 365817) / 365817 * 100") == pytest.approx(7.7938, abs=1e-4)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("abs(-3)", 3),
        ("round(2.345, 2)", 2.35),
        ("round(2.5)", 2),
        ("round(123456, -3)", 123000),
        ("max(1, 4, 2)", 4),
        ("min(3, -1.5)", -1.5),
        ("-(2 ** 3)", -8),
        ("+5", 5),
        ("2 ** -2", 0.25),
        ("1.5e3 / 3", 500),
    ],
)
def test_allowed(expression, expected):
    result = evaluate(expression)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "bad",
    [
        "__import__('os').system('x')",
        "a + 1",
        "1,000",
        "2 ** 1000",
        "1 / 0",
        "10 % 3",
        "max(x=1)",
        "(1).real",
        "'a' * 3",
        "1 < 2",
        "1" * 301,
    ],
)
def test_refused(bad):
    with pytest.raises(CalcError):
        evaluate(bad)


@pytest.mark.parametrize(
    "bad",
    [
        "True + 1",
        "1j * 2",
        "",
        "1 +",
        "1e308 * 10",
        "9e307 + 9e307",
        "0 ** -1",
        "(-8) ** 0.5",
        "((9 ** 10) ** 10) ** 10",
        "0x" + "f" * 290,
        "round(1.5, 10 ** 9)",
        "round(1.5, 0.5)",
        "abs(1, 2)",
        "max(1)",
        "min()",
        "round()",
        "abs.__call__(1)",
        "print(1)",
        "[1, 2]",
        "1 if 1 else 2",
        "lambda: 1",
        "-" * 299 + "1",
        "1 // 2",
        "1 << 2",
        "~1",
        "not 1",
    ],
)
def test_refused_attacker_shaped(bad):
    with pytest.raises(CalcError):
        evaluate(bad)


def test_error_names_the_construct():
    with pytest.raises(CalcError, match="Mod"):
        evaluate("10 % 3")
    with pytest.raises(CalcError, match="Name"):
        evaluate("a + 1")


def test_exponent_limit_is_inclusive():
    assert evaluate("2 ** 10") == 1024
    assert evaluate("2 ** -10") == pytest.approx(1 / 1024)


def test_redundant_parentheses_are_fine():
    assert evaluate("(" * 140 + "1" + ")" * 140) == 1


def test_deep_nesting_refused_by_name():
    with pytest.raises(CalcError, match="nest"):
        evaluate("-" * 100 + "1")
