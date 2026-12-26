import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

TARGET_MODEL = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def load_model(
    model_name,
    device,
    dtype,
    revision="main",
    attn_implementation="sdpa"
):

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        dtype=dtype,
        attn_implementation=attn_implementation
    )

    model = model.to(device)
    model.eval()

    return tokenizer, model
