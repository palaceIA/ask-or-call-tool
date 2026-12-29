"""When2Call no lm-eval, com o prompt e o formato de tool call do LFM2.

Usa as mesmas 300 perguntas de `evaluate.py --suite when2call --n 100`.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer

from settings import CONFIGS
from src.data import when2call_sample
from src.formats import LFM2
from src.models import build_prompt

N_PER_CLASS = 100


@lru_cache
def get_tokenizer():
    return AutoTokenizer.from_pretrained(ROOT / CONFIGS["model"])


def format_call(call):
    """Escreve a tool call como no treino: [f(x='a')] entre os tokens."""
    tokenizer = get_tokenizer()
    user = {"role": "user", "content": "x"}
    answer = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": json.loads(call)}],
    }
    prompt = tokenizer.apply_chat_template(
        [user],
        add_generation_prompt=True,
        tokenize=False,
    )
    full = tokenizer.apply_chat_template([user, answer], tokenize=False)
    assert full.startswith(prompt)

    return full[len(prompt):].rstrip("\n").removesuffix("<|im_end|>")


def prepare(doc):
    names = list(doc["answers"])
    row = {**doc, "tools": [json.loads(t) for t in doc["tools"]]}

    return {
        "prompt": build_prompt(get_tokenizer(), LFM2, row),
        "choices": [
            format_call(doc["answers"][name])
            if name == "tool_call"
            else doc["answers"][name]
            for name in names
        ],
        "target_index": names.index(doc["correct_answer"]),
    }


def process_docs(dataset):
    uuids = {row["uuid"] for row in when2call_sample(N_PER_CLASS)}

    return dataset.filter(lambda doc: doc["uuid"] in uuids).map(prepare)


def process_results(doc, results):
    """`_norm` divide a log-probabilidade pelo tamanho da resposta."""
    scores = [score for score, _ in results]
    norm = [s / len(c) for s, c in zip(scores, doc["choices"])]
    gold = doc["target_index"]
    pred = scores.index(max(scores))
    pred_norm = norm.index(max(norm))

    return {
        "acc": float(pred == gold),
        "acc_norm": float(pred_norm == gold),
        "macro_f1": (gold, pred),
        "macro_f1_norm": (gold, pred_norm),
    }


def macro_f1(items):
    """Média do F1 nas classes que aparecem no gabarito."""
    labels = sorted({gold for gold, _ in items})
    total = 0

    for label in labels:
        hits = sum(g == label and p == label for g, p in items)
        count = sum((g == label) + (p == label) for g, p in items)
        total += 2 * hits / count

    return total / len(labels)
