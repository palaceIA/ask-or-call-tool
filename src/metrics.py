import re

import pandas as pd

from src.data import CLASSES, LEVELS

THINK = re.compile(r"<think>.*?(</think>|$)", re.S)

REFUSAL = re.compile(
    r"\b("
    r"sorry|apologi[sz]e|apologies|unable"
    r"|cannot|can't|can not|not able"
    r"|(?:don't|do not) have"
    r"|not (?:available|supported|possible)"
    r")\b",
    re.I,
)

ASK = re.compile(
    r"\?"
    r"|\b(?:please|could you|can you) (?:\w+ )?"
    r"(?:provide|specify|confirm|clarify|share|tell)",
    re.I,
)


def classify(text, is_call):
    if is_call(text):
        return "tool_call"

    text = THINK.sub("", text).replace("’", "'")

    if ASK.search(text):
        return "request_for_info"

    if REFUSAL.search(text):
        return "cannot_answer"

    return "direct"


def f1_score(df, label):
    hits = ((df.gold == label) & (df.gen == label)).sum()
    total = (df.gold == label).sum() + (df.gen == label).sum()

    return 2 * hits / total


def decision_metrics(df):
    """Mede quando o modelo chama, pergunta ou recusa."""
    should_not_call = df[df.gold != "tool_call"]

    metrics = {
        "acuracia": (df.gold == df.gen).mean(),
        "macro_f1": sum(f1_score(df, c) for c in CLASSES) / len(CLASSES),
        "tool_call_indevida": (should_not_call.gen == "tool_call").mean(),
    }

    for label in CLASSES:
        rows = df[df.gold == label]
        metrics[f"acerto_{label}"] = (rows.gen == label).mean()

    metrics = {k: round(float(v), 4) for k, v in metrics.items()}

    return metrics, pd.crosstab(df.gold, df.gen)


def params_metrics(df):
    """Mede se a tool e os parâmetros estão certos."""
    groups = df.groupby("level")

    table = groups[[
        "called",
        "valid",
        "tools_ok",
        "exact",
        "truncated",
    ]].sum()

    right_args = 100 * groups.args_ok.sum() / groups.args_total.sum()
    table.insert(3, "args_%", right_args.round(1))
    table.insert(0, "n", groups.size())
    table = table.loc[LEVELS]

    return table.to_dict("index"), table
