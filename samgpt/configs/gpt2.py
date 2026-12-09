# ~124M parameters, the size of GPT-2 small: roughly 2-3 days on an RTX 3060 (12 GB).
# Needs: python prepare.py --tokens 2_600_000_000

model = dict(
    n_layer=12,
    n_head=12,
    n_embd=768,
    block_size=1024,
)

train = dict(
    out_dir="out/gpt2",
    batch_size=4,       # out of memory? halve this and double grad_accum
    grad_accum=128,     # 4 * 1024 * 128 = 524,288 tokens per step
    max_steps=4800,     # ~2.5B tokens, about 20 per parameter
    lr=6e-4,
    min_lr=6e-5,
    warmup_steps=200,
    eval_interval=200,
)
