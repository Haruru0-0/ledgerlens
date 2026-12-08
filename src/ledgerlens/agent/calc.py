"""The `calculate` tool: safe arithmetic over a small expression language.

The expression is parsed with `ast` and walked node by node. Nothing is
passed to `eval`. Only numbers, `+ - * / **`, unary `+ -` and calls to
`abs`, `round`, `min` and `max` are allowed. All arithmetic is done in
floats, so a result can never become a giant integer.
"""

import ast
import math
from collections.abc import Callable

MAX_LENGTH = 300
MAX_EXPONENT = 10
MAX_DEPTH = 50
MAX_ROUND_DIGITS = 15

_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}

_UNARY: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


class CalcError(ValueError):
    """The expression is not allowed or has no finite answer."""


def evaluate(expression: str) -> float:
    """Work out an arithmetic expression and return a finite float."""
    if len(expression) > MAX_LENGTH:
        raise CalcError(f"expression longer than {MAX_LENGTH} characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise CalcError(f"not a valid expression: {exc}") from None
    try:
        return _eval(tree.body, 0)
    except ZeroDivisionError:
        raise CalcError("division by zero") from None
    except OverflowError:
        raise CalcError("result is too large") from None


def _finite(value: object) -> float:
    # Float `**` can return a complex number (a negative base with a
    # fractional exponent); refuse anything that is not a plain real number.
    if not isinstance(value, float | int) or isinstance(value, bool):
        raise CalcError("result is not a real number")
    result = float(value)
    if not math.isfinite(result):
        raise CalcError("result is not finite")
    return result


def _eval(node: ast.expr, depth: int) -> float:
    if depth > MAX_DEPTH:
        raise CalcError(f"expression nested deeper than {MAX_DEPTH} levels")
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise CalcError(f"constant {type(value).__name__} not allowed")
        return _finite(value)
    if isinstance(node, ast.BinOp):
        binary = _BINARY.get(type(node.op))
        if binary is None:
            raise CalcError(f"operator {type(node.op).__name__} not allowed")
        left = _eval(node.left, depth + 1)
        right = _eval(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalcError(f"exponent larger than {MAX_EXPONENT}")
        return _finite(binary(left, right))
    if isinstance(node, ast.UnaryOp):
        unary = _UNARY.get(type(node.op))
        if unary is None:
            raise CalcError(f"operator {type(node.op).__name__} not allowed")
        return _finite(unary(_eval(node.operand, depth + 1)))
    if isinstance(node, ast.Call):
        return _call(node, depth)
    raise CalcError(f"{type(node).__name__} not allowed")


def _call(node: ast.Call, depth: int) -> float:
    if not isinstance(node.func, ast.Name):
        raise CalcError(f"call through {type(node.func).__name__} not allowed")
    name = node.func.id
    if node.keywords:
        raise CalcError(f"keyword arguments to {name} not allowed")
    if any(isinstance(arg, ast.Starred) for arg in node.args):
        raise CalcError(f"Starred arguments to {name} not allowed")
    count = len(node.args)
    if name == "abs" and count == 1:
        return _finite(abs(_eval(node.args[0], depth + 1)))
    if name == "round" and count in (1, 2):
        value = _eval(node.args[0], depth + 1)
        if count == 1:
            return _finite(round(value))
        digits = _eval(node.args[1], depth + 1)
        if not digits.is_integer() or abs(digits) > MAX_ROUND_DIGITS:
            raise CalcError(f"round digits must be a whole number up to {MAX_ROUND_DIGITS}")
        return _finite(round(value, int(digits)))
    if name in ("min", "max") and count >= 2:
        values = [_eval(arg, depth + 1) for arg in node.args]
        return _finite(min(values) if name == "min" else max(values))
    if name in ("abs", "round", "min", "max"):
        raise CalcError(f"wrong number of arguments to {name}")
    raise CalcError(f"function {name} not allowed")
