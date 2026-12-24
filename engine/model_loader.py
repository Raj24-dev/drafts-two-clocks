import torch 
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_model(model_name,device,dtype):

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model =AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype
    )

    model= model.to(device)
    model.eval()

    return tokenizer,model

