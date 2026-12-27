from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from settings import CONFIGS
from src.formats import FORMATS


def get_device():
    if torch.cuda.is_available():
        has_bf16 = torch.cuda.is_bf16_supported(
            including_emulation=False,
        )
        dtype = torch.bfloat16 if has_bf16 else torch.float16
        return torch.device("cuda"), dtype

    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16

    return torch.device("cpu"), torch.float32


def load_model(name, adapter=None):
    fmt = FORMATS[name]
    source = fmt.path if Path(fmt.path).exists() else fmt.hub_id
    device, dtype = get_device()

    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)

    # Não há sorteio, então estes padrões não se aplicam
    model.generation_config.temperature = None
    model.generation_config.top_p = None

    return model.to(device).eval(), tokenizer, fmt


def build_prompt(tokenizer, fmt, row):
    system = CONFIGS["system_prompt"]
    if row.get("today"):
        system += f"\n{row['today']}."

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": row["question"]},
    ]

    return tokenizer.apply_chat_template(
        messages,
        tools=row["tools"] or None,
        add_generation_prompt=True,
        tokenize=False,
        **fmt.template_args,
    )


@torch.inference_mode()
def generate(model, tokenizer, fmt, row, max_new_tokens):
    """Devolve a resposta e se ela foi cortada no limite de tokens."""
    inputs = tokenizer(
        build_prompt(tokenizer, fmt, row),
        add_special_tokens=False,
        return_tensors="pt",
    ).to(model.device)

    output = model.generate(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )

    answer = output[0, inputs.input_ids.shape[1]:]
    text = tokenizer.decode(answer, skip_special_tokens=False)

    return text, len(answer) >= max_new_tokens
