"""Avalia um modelo, com ou sem LoRA.

python scripts/evaluate.py --model lfm2
python scripts/evaluate.py --model lfm2 --adapter outputs/lora_a/final
python scripts/evaluate.py --model lfm2 --suite when2call --n 100 --fresh
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import pandas as pd
from tqdm.auto import tqdm

from settings import CONFIGS
from src.data import toolace_sample, when2call_fresh, when2call_sample
from src.formats import FORMATS
from src.metrics import classify, decision_metrics, params_metrics
from src.models import generate, load_model
from src.toolace import compare


def run_when2call(model, tokenizer, fmt, n, fresh=False):
    sample = when2call_fresh(n) if fresh else when2call_sample(n)
    rows = []

    for row in tqdm(sample, desc="when2call"):
        text, truncated = generate(
            model,
            tokenizer,
            fmt,
            row,
            max_new_tokens=256,
        )
        rows.append({
            "uuid": row["uuid"],
            "gold": row["correct_answer"],
            "gen": classify(text, fmt.is_call),
            "truncated": truncated,
            "question": row["question"],
            "response": text,
        })

    df = pd.DataFrame(rows)
    metrics, table = decision_metrics(df)

    return df, metrics, table


def run_toolace(model, tokenizer, fmt, n):
    rows = []

    for row in tqdm(toolace_sample(n), desc="toolace"):
        text, truncated = generate(
            model,
            tokenizer,
            fmt,
            row,
            max_new_tokens=512,
        )
        tool_names = {tool["name"] for tool in row["tools"]}
        calls = fmt.extract_calls(text, tool_names)

        rows.append({
            "level": row["level"],
            "truncated": truncated,
            "called": fmt.is_call(text),
            "valid": calls is not None,
            **compare(calls or [], row["calls"]),
            "question": row["question"],
            "gold": row["calls"],
            "response": text,
        })

    df = pd.DataFrame(rows)
    metrics, table = params_metrics(df)

    return df, metrics, table


SUITES = {
    "when2call": run_when2call,
    "toolace": run_toolace,
}


def git(*args):
    result = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def write_json(path, content):
    text = json.dumps(content, indent=2, ensure_ascii=False)
    path.write_text(text)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        choices=FORMATS,
        required=True,
    )
    parser.add_argument(
        "--adapter",
        help="pasta do LoRA",
    )
    parser.add_argument(
        "--suite",
        choices=[*SUITES, "all"],
        default="all",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=20,
        help="exemplos por classe ou nível (toolace: até 100)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="when2call: só perguntas inéditas, para a confirmação final",
    )
    parser.add_argument(
        "--name",
        help="nome da rodada",
    )
    args = parser.parse_args()

    if args.fresh and args.suite != "when2call":
        parser.error("--fresh exige --suite when2call")

    return args


def create_run(args):
    """Cria a pasta da rodada e registra como ela foi feita."""
    kind = "lora" if args.adapter else "original"
    now = f"{datetime.now():%Y%m%d-%H%M%S}"
    sample = "_fresh" if args.fresh else ""
    name = args.name or f"{args.model}_{kind}_n{args.n}{sample}_{now}"

    # Falha se a pasta já existir, para não apagar outra rodada
    run_dir = Path("results/runs") / name
    run_dir.mkdir(parents=True)

    changes = git(
        "status",
        "--porcelain",
        "--",
        "src",
        "scripts",
        "settings.py",
    )
    packages = ["torch", "transformers", "peft"]

    write_json(run_dir / "config.json", {
        **vars(args),
        "system_prompt": CONFIGS["system_prompt"],
        "seed": CONFIGS["seed"],
        "commit": git("rev-parse", "HEAD"),
        "codigo_modificado": bool(changes),
        "versoes": {p: version(p) for p in packages},
    })

    return run_dir


def main():
    args = parse_args()
    run_dir = create_run(args)
    model, tokenizer, fmt = load_model(args.model, args.adapter)

    suites = SUITES if args.suite == "all" else [args.suite]
    metrics = {}

    for suite in suites:
        options = {"fresh": True} if args.fresh else {}
        df, metrics[suite], table = SUITES[suite](
            model,
            tokenizer,
            fmt,
            args.n,
            **options,
        )
        df.to_json(
            run_dir / f"{suite}.jsonl",
            orient="records",
            lines=True,
            force_ascii=False,
        )
        write_json(run_dir / "metrics.json", metrics)

        print(f"\n== {suite}\n{table.to_string()}")
        if suite == "when2call":
            print(json.dumps(metrics[suite], indent=2))

    print("\nResultados em", run_dir)


if __name__ == "__main__":
    main()
