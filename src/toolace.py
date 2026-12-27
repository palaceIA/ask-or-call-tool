"""Leitura do ToolACE e comparação de tool calls: [f(x="a"), g(y=1)]."""
import ast
import json
import re

CONSTANTS = {
    "true": True,
    "false": False,
    "null": None,
}


def key(text):
    return text.strip().lower()


def _value(node):
    if isinstance(node, ast.Name) and node.id in CONSTANTS:
        return CONSTANTS[node.id]

    if isinstance(node, ast.Dict):
        return {
            _value(k): _value(v)
            for k, v in zip(node.keys, node.values)
        }

    if isinstance(node, (ast.List, ast.Tuple)):
        return [_value(item) for item in node.elts]

    return ast.literal_eval(node)


def _replace_names(text, tool_names):
    """Troca nomes como "Market Trends API", inválidos em Python, por FN0."""
    known = {}
    longest_first = sorted(tool_names, key=len, reverse=True)

    for i, name in enumerate(longest_first):
        variants = {
            name,
            name.replace(" ", "_"),
            name.replace(" ", ""),
        }

        for variant in variants:
            pattern = rf"(?<![\w.]){re.escape(variant)}\("
            text, found = re.subn(pattern, f"FN{i}(", text)

            if found:
                known[f"FN{i}"] = name

    return text, known


def _is_simple_call(node):
    return (
        isinstance(node, ast.Call)
        and not node.args
        and all(k.arg is not None for k in node.keywords)
    )


def parse_calls(text, tool_names):
    """Devolve [(tool, argumentos), ...], ou None se o texto for inválido."""
    text, known = _replace_names(text, tool_names)

    try:
        tree = ast.parse(text.strip(), mode="eval").body

        if not isinstance(tree, ast.List) or not tree.elts:
            return None

        calls = []

        for node in tree.elts:
            if not _is_simple_call(node):
                return None

            name = ast.unparse(node.func)
            args = {k.arg: _value(k.value) for k in node.keywords}
            calls.append((known.get(name, name), args))

        return calls

    except (SyntaxError, ValueError, TypeError):
        return None


def missing_required(calls, tools):
    """Há parâmetro obrigatório faltando em alguma chamada?"""
    by_name = {tool["name"]: tool for tool in tools}

    for name, args in calls:
        if name not in by_name:
            continue

        parameters = by_name[name].get("parameters") or {}
        required = parameters.get("required") or []

        if set(required) - set(args):
            return True

    return False


def is_nested(args):
    for value in args.values():
        if isinstance(value, dict):
            return True

        if isinstance(value, list):
            if any(isinstance(item, (dict, list)) for item in value):
                return True

    return False


def get_level(calls):
    if len(calls) > 1:
        return "multipla"

    _, args = calls[0]
    return "aninhada" if is_nested(args) else "simples"


def _read_tools(system):
    start = system.find("[{")
    if start < 0:
        return None

    try:
        tools, _ = json.JSONDecoder().raw_decode(system[start:])
    except json.JSONDecodeError:
        return None

    return tools if all("name" in tool for tool in tools) else None


def _read_today(system):
    match = re.search(
        r"Today is [^\n]*?(?=\.\.|\.?Here is|\n|$)",
        system,
    )
    return match.group(0) if match else None


def load_toolace(path):
    """Primeira resposta de cada conversa, se for uma chamada completa."""
    with open(path) as f:
        data = json.load(f)

    rows = []
    seen = set()

    for item in data:
        first, second = item["conversations"][:2]
        question = first["value"]
        tools = _read_tools(item["system"])

        if not tools or first["from"] != "user" or key(question) in seen:
            continue

        names = {tool["name"] for tool in tools}
        calls = parse_calls(second["value"], names)

        if not calls or missing_required(calls, tools):
            continue

        if any(name not in names for name, _ in calls):
            continue

        seen.add(key(question))
        rows.append({
            "question": question,
            "tools": tools,
            "calls": calls,
            "today": _read_today(item["system"]),
            "level": get_level(calls),
        })

    return rows


def normalize(value):
    """Ignora maiúsculas, espaços e a diferença entre 5, 5.0 e "5"."""
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}

    if isinstance(value, list):
        return [normalize(v) for v in value]

    if isinstance(value, bool) or value is None:
        return str(value).lower()

    try:
        return float(value)
    except (TypeError, ValueError):
        return re.sub(r"\s+", " ", str(value)).strip().lower()


def _count_hits(pred_args, gold_args):
    return sum(
        name in pred_args
        and normalize(pred_args[name]) == normalize(value)
        for name, value in gold_args.items()
    )


def compare(pred, gold):
    """Compara as chamadas sem exigir a mesma ordem."""
    remaining = list(pred)
    args_ok = 0
    args_total = 0
    exact_calls = 0

    for name, args in gold:
        args_total += len(args)
        candidates = [call for call in remaining if call[0] == name]

        if not candidates:
            continue

        best = max(
            candidates,
            key=lambda call: (_count_hits(call[1], args), -len(call[1])),
        )
        remaining.remove(best)

        args_ok += _count_hits(best[1], args)
        exact_calls += normalize(best[1]) == normalize(args)

    pred_names = sorted(name for name, _ in pred)
    gold_names = sorted(name for name, _ in gold)

    return {
        "tools_ok": pred_names == gold_names,
        "args_ok": args_ok,
        "args_total": args_total,
        "exact": exact_calls == len(gold) == len(pred),
    }
