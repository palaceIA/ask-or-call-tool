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

# Tamanhos (n por classe) das amostras já usadas para tomar decisões
SEEN_SAMPLES = [20, 100]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def when2call_pool():
    """Exemplos do test_mcq, sem os do test_llm_judge."""
    paths = CONFIGS["datasets"]

    judge_ids = {
        row["uuid"]
        for row in read_jsonl(paths["test_llm_judge"])
    }

    return [
        row
        for row in read_jsonl(paths["test_mcq"])
        if row["uuid"] not in judge_ids
    ]


def parse_tools(rows):
    return [
        {**row, "tools": [json.loads(t) for t in row["tools"]]}
        for row in rows
    ]


def question_key(row):
    return row["question"].strip().lower()


def when2call_sample(n):
    """n exemplos por classe, sempre os mesmos para o mesmo n."""
    pool = when2call_pool()
    rng = random.Random(CONFIGS["seed"])
    sample = []

    for label in CLASSES:
        rows = [r for r in pool if r["correct_answer"] == label]
        sample += rng.sample(rows, n)

    return parse_tools(sample)


def when2call_fresh(n):
    """n exemplos por classe com perguntas que ainda não usamos.

    A mesma pergunta aparece várias vezes no teste, com tools diferentes.
    Por isso, a exclusão é pelo texto, e nenhuma pergunta se repete.
    """
    used = {
        question_key(row)
        for size in SEEN_SAMPLES
        for row in when2call_sample(size)
    }
    pool = when2call_pool()
    rng = random.Random(CONFIGS["seed"])
    sample = []

    for label in CLASSES:
        rows = [r for r in pool if r["correct_answer"] == label]
        selected = []

        for row in rng.sample(rows, len(rows)):
            if len(selected) == n:
                break

            if question_key(row) not in used:
                used.add(question_key(row))
                selected.append(row)

        if len(selected) < n:
            raise ValueError(
                f"Só há {len(selected)} perguntas inéditas "
                f"de {label}; use um --n menor"
            )

        sample += selected

    return parse_tools(sample)


def toolace_sample(n):
    """n exemplos por nível do teste reservado (no máximo 100)."""
    test = read_jsonl(CONFIGS["processed"]["toolace_test"])
    sample = []

    for level in LEVELS:
        rows = [r for r in test if r["level"] == level]
        sample += rows[:n]

    return sample
