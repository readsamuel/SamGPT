# Chat fine-tuning of the small model (configs/small.py) on smol-smoltalk.
# Needs: out/small/best.pt (from train.py) and python prepare_chat.py
# The model's size comes from the checkpoint, so only training settings live here.

train = dict(
    init_from="out/small/best.pt",
    out_dir="out/small-chat",
    data_dir="data/chat",
    batch_size=8,       # out of memory? halve this and double grad_accum
    grad_accum=16,      # 8 * 1024 * 16 = 131,072 tokens per step
    epochs=1.0,         # max_steps is worked out from the data size
    lr=2e-4,            # gentler than pretraining (1e-3), so it keeps what it learned
    min_lr=2e-5,
    warmup_steps=50,
    weight_decay=0.0,
    eval_interval=200,
    eval_steps=20,
    log_interval=10,
)
