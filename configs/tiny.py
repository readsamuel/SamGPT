# ~7M parameters: a few minutes on a Mac, to check everything runs end to end.
# Needs a small dataset: python prepare.py --tokens 5_000_000
# (Most of the 7M is the token embedding table, so this model is tiny underneath.)

model = dict(
    n_layer=4,
    n_head=4,
    n_embd=128,
    block_size=256,
)

train = dict(
    out_dir="out/tiny",
    batch_size=16,
    grad_accum=2,       # 16 * 256 * 2 = 8,192 tokens per step
    max_steps=300,      # ~2.5M tokens
    lr=1e-3,
    min_lr=1e-4,
    warmup_steps=30,
    eval_interval=100,
    eval_steps=10,
    log_interval=10,
)
