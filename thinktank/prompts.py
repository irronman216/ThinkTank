"""Fixed prompt templates shared across training and evaluation."""

SYSTEM_PROMPT = (
    "You are a helpful assistant. Think through the problem step by step "
    "inside <think> </think> tags, then give only the final answer inside "
    "<answer> </answer> tags."
)


def build_messages(problem: str) -> list[dict[str, str]]:
    """Build chat messages for a problem using the fixed ThinkTank prompt."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem.strip()},
    ]


def format_plain_prompt(problem: str) -> str:
    """Fallback plain-text prompt for base models without a chat template."""
    return f"System: {SYSTEM_PROMPT}\nUser: {problem.strip()}\nAssistant: <think>"
