"""Como cada modelo recebe as tools e escreve uma tool call."""
import json
import re

from settings import CONFIGS
from src.toolace import parse_calls


class LFM2:
    path = CONFIGS["model"]
    hub_id = CONFIGS["model_id"]
    template_args = {}

    CALL_BLOCK = re.compile(
        r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>",
        re.S,
    )

    @staticmethod
    def is_call(text):
        return "<|tool_call_start|>" in text

    @classmethod
    def extract_calls(cls, text, tool_names):
        blocks = [
            parse_calls(block, tool_names)
            for block in cls.CALL_BLOCK.findall(text)
        ]

        if not blocks or not all(blocks):
            return None

        return [call for block in blocks for call in block]


class Llama:
    path = CONFIGS["model_llama"]
    hub_id = "meta-llama/Llama-3.2-3B-Instruct"

    # O template padrão manda responder com uma chamada.
    # A data fixa mantém o resultado reproduzível.
    template_args = {
        "tools_in_user_message": False,
        "date_string": "26 Jul 2024",
    }

    CALL = re.compile(
        r'<\|python_tag\|>'
        r'|"name"\s*:\s*"[^"]+"\s*,'
        r'\s*"(?:parameters|arguments)"\s*:'
    )

    @classmethod
    def is_call(cls, text):
        return bool(cls.CALL.search(text))

    @staticmethod
    def extract_calls(text, tool_names):
        decoder = json.JSONDecoder()
        calls = []
        start = text.find("{")

        while start >= 0:
            try:
                call, end = decoder.raw_decode(text, start)
            except json.JSONDecodeError:
                return None

            args = call.get("parameters", call.get("arguments"))

            if "name" not in call or not isinstance(args, dict):
                return None

            calls.append((call["name"], args))
            start = text.find("{", end)

        return calls or None


FORMATS = {
    "lfm2": LFM2,
    "llama": Llama,
}
