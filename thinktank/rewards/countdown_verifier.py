"""Safe AST-based verifier for Countdown equation tasks."""

from __future__ import annotations

import ast
import operator
from collections import Counter
from fractions import Fraction

from thinktank.rewards.math_verifier import extract_answer

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _eval_ast(node: ast.AST, used_numbers: list[int]) -> Fraction:
    """Recursively evaluate an allowed arithmetic AST using exact Fractions."""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, used_numbers)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError(f"Only integer literals allowed, got {node.value!r}")
        used_numbers.append(node.value)
        return Fraction(node.value)

    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        left = _eval_ast(node.left, used_numbers)
        right = _eval_ast(node.right, used_numbers)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero in Countdown expression")
        return op_fn(left, right)

    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def verify_countdown_equation(
    equation: str,
    numbers: list[int],
    target: int,
    *,
    require_all_numbers: bool = True,
) -> bool:
    """Verify that `equation` uses `numbers` with +,-,*,/ to equal `target`."""
    if not equation or not equation.strip():
        return False

    expr = equation.strip()
    if "=" in expr:
        parts = expr.split("=")
        if len(parts) != 2:
            return False
        expr = parts[0].strip()

    try:
        tree = ast.parse(expr, mode="eval")
        used: list[int] = []
        value = _eval_ast(tree, used)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return False

    if value != Fraction(target):
        return False

    used_counts = Counter(used)
    available_counts = Counter(numbers)
    if require_all_numbers:
        return used_counts == available_counts
    return all(used_counts[num] <= available_counts[num] for num in used_counts)


def countdown_correctness_reward(
    completion: str,
    numbers: list[int],
    target: int,
    *,
    require_all_numbers: bool = True,
) -> float:
    """Return 1.0 if extracted equation from completion solves the Countdown puzzle."""
    eq = extract_answer(completion)
    return (
        1.0
        if verify_countdown_equation(
            eq, numbers, target, require_all_numbers=require_all_numbers
        )
        else 0.0
    )
