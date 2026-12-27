import json
import random

from settings import CONFIGS

CLASSES = [
    "tool_call",
    "request_for_info",
    "cannot_answer",
]

LEVELS = [
    "simples",
    "aninhada",
    "multipla",
]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def when2call_sample(n):
    """n exemplos por classe do test_mcq, sem os do test_llm_judge."""
    paths = CONFIGS["datasets"]

    judge_ids = {
        row["uuid"]
        for row in read_jsonl(paths["test_llm_judge"])
    }
    pool = [
        row
        for row in read_jsonl(paths["test_mcq"])
        if row["uuid"] not in judge_ids
    ]

    rng = random.Random(CONFIGS["seed"])
    sample = []

    for label in CLASSES:
        rows = [r for r in pool if r["correct_answer"] == label]
        sample += rng.sample(rows, n)

    return [
        {**row, "tools": [json.loads(t) for t in row["tools"]]}
        for row in sample
    ]


def toolace_sample(n):
    """n exemplos por nível do teste reservado (no máximo 100)."""
    test = read_jsonl(CONFIGS["processed"]["toolace_test"])
    sample = []

    for level in LEVELS:
        rows = [r for r in test if r["level"] == level]
        sample += rows[:n]

    return sample
