
import argparse, os, resource, sys
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, GPTConfig

def get_hidden(model, tokens):
    b, t = tokens.size()
    pos = torch.arange(0, t, dtype=torch.long)
    x = model.transformer.drop(model.transformer.wte(tokens) + model.transformer.wpe(pos))
    for block in model.transformer.h:
        x = block(x)
    return model.transformer.ln_f(x)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["ordinary", "chunked"], required=True)
    p.add_argument("--chunk-size", type=int, default=256)
    args = p.parse_args()

    torch.manual_seed(1337)
    cfg = GPTConfig(block_size=64, vocab_size=50257, n_layer=4, n_head=4, n_embd=256, dropout=0.0, bias=True)
    model = GPT(cfg)
    model.train()

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "shakespeare")
    train_data = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
    torch.manual_seed(2)
    ix = torch.randint(len(train_data) - 64, (32,))
    tokens = torch.stack([torch.from_numpy((train_data[i:i + 64]).astype(np.int64)) for i in ix])

    hidden = get_hidden(model, tokens)[:, :-1]
    targets = tokens[:, 1:].reshape(-1)
    hidden_flat = hidden.reshape(-1, hidden.size(-1))

    if args.mode == "ordinary":
        logits = model.lm_head(hidden_flat)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
    else:
        n = hidden_flat.size(0)
        total_loss = torch.zeros(())
        for start in range(0, n, args.chunk_size):
            end = min(start + args.chunk_size, n)
            chunk_logits = model.lm_head(hidden_flat[start:end])
            chunk_loss = F.cross_entropy(chunk_logits, targets[start:end], reduction="sum")
            total_loss = total_loss + chunk_loss
        loss = total_loss / n
        loss.backward()

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024  # Linux reports KB, macOS reports bytes
    print(f"RESULT mode={args.mode} loss={loss.item():.6f} peak_rss_mb={peak / 1024 / 1024:.2f}")

if __name__ == "__main__":
    main()
