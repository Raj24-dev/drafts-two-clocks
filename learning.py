logits = [0.2, 1.5, 0.7, 2.8, 0.9]

token_id = max(range(len(logits)), key=lambda i: logits[i])

print(token_id)

