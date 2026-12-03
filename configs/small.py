# ~51M parameters: the first real run, roughly overnight on an RTX 3060 (12 GB).
# Needs: python prepare.py --tokens 1_000_000_000

model = dict(
    n_layer=8,
    n_head=8,
    n_embd=512,
    block_size=1024,
)

train = dict(
    out_dir="out/small",
    batch_size=8,       # out of memory? halve this and double grad_accum
    grad_accum=64,      # 8 * 1024 * 64 = 524,288 tokens per step
    max_steps=1900,     # ~1.0B tokens, about 20 per parameter
    lr=1e-3,
    min_lr=1e-4,
    warmup_steps=100,
    eval_interval=100,
)
