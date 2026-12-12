"""Safe AST-based arithmetic evaluator; never uses eval()."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, DecimalException

from lodestar.errors import ToolInputError

MAX_EXPR_LEN = 200
MAX_AST_DEPTH = 20
MAX_EXPONENT = 1000.0
MAX_MAGNITUDE = Decimal("1e100")
_QUANTIZE_MIN = Decimal("1e-6")
_QUANTIZE_LIMIT = Decimal("1e15")

_CURRENCY_RE = re.compile(r"\$(?=\d)")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_SPELLED_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s+percent\b", re.IGNORECASE)
_CARET_POW_RE = re.compile(r"\^")
_PCT_OF_PAREN_START_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s+of\s+\(", re.IGNORECASE)
_PCT_OF_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s+of\s+(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_PCT_GROWTH_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s+(?:growth|increase)\s+(?:on|over|from)\s+(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_PCT_DECREASE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s+(?:decrease|reduction|decline|discount)\s+(?:on|off|from)\s+(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_STANDALONE_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%(?!\s*[-+\d(])")


@dataclass(frozen=True, slots=True)
class CalcResult:
    value: float
    normalised: str


def _rewrite_pct_of_parens(expr: str) -> str:
    """Rewrite `P% of (...)` with arbitrary nested parentheses into `((P / 100) * (...))`."""
    while (match := _PCT_OF_PAREN_START_RE.search(expr)) is not None:
        open_idx = match.end() - 1
        depth = 0
        close_idx = -1
        for idx in range(open_idx, len(expr)):
            if expr[idx] == "(":
                depth += 1
            elif expr[idx] == ")":
                depth -= 1
                if depth == 0:
                    close_idx = idx
                    break
        if close_idx == -1:
            break
        pct = match.group(1)
        inner = expr[open_idx : close_idx + 1]
        expr = f"{expr[: match.start()]}(({pct} / 100) * {inner}){expr[close_idx + 1 :]}"
    return expr


def normalise_expression(expr: str) -> str:
    """Normalise human math phrases (currency, commas, percentages) into arithmetic."""
    s = expr.strip()
    if not s:
        raise ToolInputError("Expression cannot be empty.")
    if len(s) > MAX_EXPR_LEN:
        raise ToolInputError(f"Expression exceeds {MAX_EXPR_LEN} character limit.")
    s = _CURRENCY_RE.sub("", s)
    s = _THOUSANDS_RE.sub("", s)
    s = _SPELLED_PCT_RE.sub(r"\1%", s)
    s = _CARET_POW_RE.sub("**", s)
    s = _PCT_GROWTH_RE.sub(r"(\2 * (1 + \1 / 100))", s)
    s = _PCT_DECREASE_RE.sub(r"(\2 * (1 - \1 / 100))", s)
    s = _rewrite_pct_of_parens(s)
    s = _PCT_OF_RE.sub(r"((\1 / 100) * \2)", s)
    s = _STANDALONE_PCT_RE.sub(r"(\1 / 100)", s)
    return s


def _check_bounds(val: Decimal) -> Decimal:
    if not val.is_finite() or abs(val) > MAX_MAGNITUDE:
        raise ToolInputError("Intermediate or final value exceeds safe magnitude bounds.")
    return val


def _eval_node(node: ast.AST, depth: int) -> Decimal:
    if depth > MAX_AST_DEPTH:
        raise ToolInputError(f"Expression nesting exceeds max depth of {MAX_AST_DEPTH}.")

    if isinstance(node, ast.Expression):
        return _eval_node(node.body, depth + 1)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolInputError(f"Unsupported constant type: {type(node.value).__name__}")
        if not math.isfinite(float(node.value)):
            raise ToolInputError("Non-finite numeric literal is not allowed.")
        return _check_bounds(Decimal(str(node.value)))

    if isinstance(node, ast.UnaryOp):
        val = _eval_node(node.operand, depth + 1)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise ToolInputError(f"Unsupported unary operator: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, depth + 1)
        right = _eval_node(node.right, depth + 1)
        return _check_bounds(_apply_binop(node.op, left, right))

    raise ToolInputError(f"Disallowed syntax element: {type(node).__name__}")


_SIMPLE_BINOPS: dict[type[ast.operator], Callable[[Decimal, Decimal], Decimal]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
}


def _apply_binop(op: ast.operator, left: Decimal, right: Decimal) -> Decimal:
    simple = _SIMPLE_BINOPS.get(type(op))
    if simple is not None:
        return simple(left, right)
    if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)):
        if right == 0:
            raise ToolInputError("Division or modulo by zero.")
        if isinstance(op, ast.Div):
            return left / right
        return left // right if isinstance(op, ast.FloorDiv) else left % right
    if isinstance(op, ast.Pow):
        if abs(float(right)) > MAX_EXPONENT:
            raise ToolInputError(f"Exponent magnitude exceeds {MAX_EXPONENT}.")
        try:
            if right == right.to_integral_value():
                return left ** int(right)
            if left < 0:
                raise ToolInputError("Negative base with fractional exponent is not supported.")
            res = float(left) ** float(right)
            if isinstance(res, complex) or not math.isfinite(res):
                raise ToolInputError("Power result overflowed or is non-real.")
            return Decimal(str(res))
        except (DecimalException, OverflowError, ValueError, TypeError) as exc:
            raise ToolInputError(f"Invalid power operation: {exc}") from exc
    raise ToolInputError(f"Unsupported binary operator: {type(op).__name__}")


def evaluate_expression(expr: str) -> CalcResult:
    """Safely evaluate a bounded arithmetic expression and return value + normalised form."""
    normalised = normalise_expression(expr)
    try:
        tree = ast.parse(normalised, mode="eval")
    except SyntaxError as exc:
        raise ToolInputError(f"Invalid arithmetic syntax: {exc.msg}") from exc

    try:
        dec_result = _eval_node(tree, depth=0)
        mag = abs(dec_result)
        if _QUANTIZE_MIN <= mag < _QUANTIZE_LIMIT:
            dec_result = dec_result.quantize(Decimal("1e-10"), rounding=ROUND_HALF_UP).normalize()
        elif mag != 0:
            dec_result = dec_result.normalize()
    except (DecimalException, OverflowError) as exc:
        raise ToolInputError(f"Arithmetic overflow or precision error: {exc}") from exc

    value = float(dec_result)
    if not math.isfinite(value):
        raise ToolInputError("Calculation result is not finite.")
    return CalcResult(value=value, normalised=normalised)
