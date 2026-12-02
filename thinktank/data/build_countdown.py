"""Synthetic Countdown dataset generator for Phase 2 scratch GRPO validation."""

from __future__ import annotations

import argparse
import json
import random
from fractions import Fraction
from pathlib import Path
from typing import Any

OPS = ("+", "-", "*", "/")


def _apply(a: Fraction, b: Fraction, op: str) -> Fraction | None:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        if b == 0:
            return None
        return a / b
    raise ValueError(f"Unknown op: {op}")


def _random_expression(
    numbers: list[int], rng: random.Random
) -> tuple[Fraction, str] | None:
    """Combine all numbers using random binary operations into a single expression."""
    items: list[tuple[Fraction, str]] = [(Fraction(n), str(n)) for n in numbers]
    rng.shuffle(items)

    while len(items) > 1:
        a_val, a_str = items.pop()
        b_val, b_str = items.pop()
        op = rng.choice(OPS)
        res = _apply(a_val, b_val, op)
        if res is None:
            return None
        expr = f"({a_str} {op} {b_str})" if len(items) > 0 else f"{a_str} {op} {b_str}"
        items.append((res, expr))

    return items[0]


def generate_countdown_puzzles(
    num_samples: int,
    *,
    num_operands: int = 4,
    min_num: int = 1,
    max_num: int = 25,
    min_target: int = 10,
    max_target: int = 100,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate solvable Countdown puzzles with guaranteed integer targets."""
    rng = random.Random(seed)
    puzzles: list[dict[str, Any]] = []
    seen: set[tuple[tuple[int, ...], int]] = set()

    while len(puzzles) < num_samples:
        numbers = [rng.randint(min_num, max_num) for _ in range(num_operands)]
        built = _random_expression(numbers, rng)
        if built is None:
            continue
        value, expr = built
        if value.denominator != 1:
            continue
        target = int(value)
        if not (min_target <= target <= max_target):
            continue

        key = (tuple(sorted(numbers)), target)
        if key in seen:
            continue
        seen.add(key)

        prompt = (
            f"Using the numbers {numbers}, create an arithmetic equation using "
            f"+, -, *, / and parentheses that equals {target}. "
            f"Use each number exactly once."
        )
        puzzles.append(
            {
                "numbers": numbers,
                "target": target,
                "solution": expr,
                "problem": prompt,
            }
        )

    return puzzles


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """Write puzzle records as JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Countdown train/test JSONL datasets.")
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--num-operands", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("data/countdown"))
    args = parser.parse_args()

    all_puzzles = generate_countdown_puzzles(
        args.train_size + args.test_size,
        num_operands=args.num_operands,
        seed=args.seed,
    )
    save_jsonl(all_puzzles[: args.train_size], args.out_dir / "train.jsonl")
    save_jsonl(all_puzzles[args.train_size :], args.out_dir / "test.jsonl")
    print(f"Generated {args.train_size} train and {args.test_size} test puzzles in {args.out_dir}")


if __name__ == "__main__":
    main()
