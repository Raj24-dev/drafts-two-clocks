import torch
import time
from .model_loader import load_model
def generate_without_cache(model, tokenizer, prompt, max_new_tokens):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to(model.device)

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    prompt_length = input_ids.shape[1]

    with torch.inference_mode():

        for step in range(max_new_tokens):

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False
            )

            next_token = torch.argmax(
                outputs.logits[:, -1, :],
                dim=-1,
                keepdim=True
            )

            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

            attention_mask = torch.cat(
                [attention_mask, torch.ones_like(next_token)],
                dim=1
            )

            print(
                "Step:", step + 1,
                "Token:", repr(tokenizer.decode(next_token[0]))
            )

    generated_ids = input_ids[0, prompt_length:]

    return generated_ids.tolist()


def generate_with_cache(model, tokenizer, prompt, max_new_tokens):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to(model.device)

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    past_key_values = None
    generated_ids = []

    with torch.inference_mode():

        for step in range(max_new_tokens):

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True
            )
          

            past_key_values = outputs.past_key_values

            next_token = torch.argmax(
                outputs.logits[:, -1, :],
                dim=-1,
                keepdim=True
            )

            generated_ids.append(next_token.item())

            print(
                "Step:", step + 1,
                "Input shape:", input_ids.shape,
                "Token:", repr(tokenizer.decode(next_token[0]))
            )

            input_ids = next_token

            attention_mask = torch.cat(
                [attention_mask, torch.ones_like(next_token)],
                dim=1
            )

    return generated_ids

def main():

    tokenizer,model = load_model(
        model_name="Qwen/Qwen2.5-1.5B",
        device="cpu",
        dtype=torch.float32
    )

    print("Model loaded Successfully",model.name_or_path)
    print("Device:", model.device)
    print("parameter:",sum(p.numel() for p in model.parameters()))

    prompt =  "The capital of France is"

    start = time.perf_counter()

    result1=generate_without_cache(
        model,tokenizer,prompt,15
    )
    time1= time.perf_counter()-start

    start= time.perf_counter()

    result2 = generate_with_cache(
        model,tokenizer, prompt,15
    )
    time2= time.perf_counter()-start

    print("Without cache IDs:", result1)
    print("With cache IDs:", result2)

    print("Exact match:", result1 == result2)

    print("Without cache text:", tokenizer.decode(result1))
    print("With cache text:", tokenizer.decode(result2))

    print("Without cache time:", time1)
    print("With cache time:", time2)

    print("Speedup:", time1 / time2)
    # prompt = "The capital of France is"

    # inputs =tokenizer(
    #     prompt,
    #     return_tensors="pt",
    #     add_special_tokens=False
    # ).to(model.device)

    # with torch.inference_mode():
    #     outputs = model(**inputs, use_cache=False)

    # logits=outputs.logits

    # next_token_logits= logits[:,-1,:]

    # next_token_id =torch.argmax(
    #     next_token_logits,
    #     dim=-1
    # ).item()

    # print("Input Ids:", inputs["input_ids"])
    # print("Logits shape:", logits.shape)
    # print("Next token ID:", next_token_id)
    # print("Next token:", repr(tokenizer.decode([next_token_id])))
    

if __name__=="__main__":
    main()
