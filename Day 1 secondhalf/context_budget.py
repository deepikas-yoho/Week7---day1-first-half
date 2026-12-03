"""Week 7 Day 1 (second half) - Task 2: context token budget (+ bonus).

Counts tokens, fits chunks to a budget, runs the k=2/5/10 test on a simulated
4000-token window, and compares best-chunk position (first / middle / last).
"""
import tiktoken

from query_pipeline import (PROMPT_TEMPLATE, SYSTEM_PROMPT, ask_llm, build_prompt,
                            retrieve)

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def fit_context(chunks: list[dict], budget: int) -> tuple[list[dict], int]:
    """Add chunks in rank order until the next one would exceed the budget."""
    selected, used = [], 0
    for c in chunks:
        n = count_tokens(c["text"])
        if used + n > budget:
            break
        selected.append(c)
        used += n
    return selected, used


def context_budget(window: int, question: str, reserved_output: int) -> int:
    """Tokens left for retrieved chunks after system prompt, template, question, output."""
    template_overhead = count_tokens(PROMPT_TEMPLATE.format(context="", question=""))
    fixed = count_tokens(SYSTEM_PROMPT) + template_overhead + count_tokens(question) + reserved_output
    return max(window - fixed, 0)


def is_correct(answer_text: str, expected: str) -> bool:
    return expected.lower() in answer_text.lower()


def run_k_test(question: str, expected: str, ks=(2, 5, 10),
               window: int = 4000, reserved_output: int = 500) -> None:
    budget = context_budget(window, question, reserved_output)
    print(f"\nWindow={window}  system={count_tokens(SYSTEM_PROMPT)}  "
          f"question={count_tokens(question)}  reserved_output={reserved_output}  "
          f"-> chunk budget={budget}")
    print(f"\n{'k':>3} | {'chunks used':>11} | {'context tokens':>14} | answer correct")
    print("-" * 56)
    for k in ks:
        chunks, used = fit_context(retrieve(question, k), budget)
        ans = ask_llm(build_prompt(question, chunks), max_tokens=reserved_output)
        print(f"{k:>3} | {len(chunks):>11} | {used:>14} | {'Y' if is_correct(ans, expected) else 'N'}")


def run_position_test(question: str, expected: str, k: int = 10) -> None:
    """Lost-in-the-middle + bonus: put the best chunk first / middle / last."""
    chunks = retrieve(question, k)
    best, rest = chunks[0], chunks[1:]
    mid = len(rest) // 2
    layouts = {
        "best FIRST": [best] + rest,
        "best MIDDLE": rest[:mid] + [best] + rest[mid:],
        "best LAST": rest + [best],
    }
    print(f"\nPosition test (k={k}) for: {question}")
    for name, ordered in layouts.items():
        ans = ask_llm(build_prompt(question, ordered))
        print(f"  {name:<12} tokens={sum(count_tokens(c['text']) for c in ordered):>5} "
              f"correct={'Y' if is_correct(ans, expected) else 'N'} | {ans[:100]}")


def recommended_split(window: int = 8192) -> None:
    split = {"system prompt + template": 0.05, "question + chat history": 0.08,
             "retrieved chunks": 0.57, "reserved output": 0.20, "safety margin": 0.10}
    print(f"\nRecommended budget split for a {window}-token model:")
    for name, pct in split.items():
        print(f"  {name:<26} {pct:>4.0%}  ~{int(window * pct)} tokens")


if __name__ == "__main__":
    # Edit the question and a short expected keyword from YOUR documents
    Q = "How many casual leaves per year?"
    EXPECTED = "12"
    run_k_test(Q, EXPECTED)
    run_position_test(Q, EXPECTED)
    recommended_split()
