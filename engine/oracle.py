
import torch


@torch.inference_mode()
def greedy_oracle(model, prompt_ids, output_tokens):

    device = model.device
    cache = None
    cached_tokens = 0

    def forward(ids):
        nonlocal cache, cached_tokens

        input_ids = torch.tensor(
            [ids],
            dtype=torch.long,
            device=device
        )

        attention_mask = torch.ones(
            (1, cached_tokens + len(ids)),
            dtype=torch.long,
            device=device
        )

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=True
        )

        cache = outputs.past_key_values
        cached_tokens += len(ids)

        return outputs.logits[:, -1, :]

    # Make sure the prompt is not empty.
    if not prompt_ids:
        raise ValueError("Prompt cannot be empty")

    # Process first prefill chunk.
    logits = forward(prompt_ids[:128])

    # Process remaining prefill chunks.
    for start in range(128, len(prompt_ids), 128):

        chunk = prompt_ids[start:start + 128]
        logits = forward(chunk)

    generated = []

    # Greedy decoding.
    for i in range(output_tokens):

        token = logits.argmax(dim=-1).item()
        generated.append(token)

        if i + 1 < output_tokens:
            logits = forward([token])

    return generated
