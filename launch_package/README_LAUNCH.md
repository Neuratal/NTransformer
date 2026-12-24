# MoE 200M Launch Package

Launch package for training the verified Phase-2 MoE 200M model (C2 English
support bot). Ready to run once the Phase-3 corpus download completes.

## Architecture decision (finalized)

MoE 200M — E=16 experts, top-2 routing, aux-free load balancing.
Verified Phase-2 throughput on RTX 4060 Laptop (B=8, ga=1, BF16,
adamw_int8, T=512): **161,355 tok/s med**, peak VRAM **2.54 GiB** (6.8 GiB cap).

## Package contents

```
launch_package/
├── configs/
│   ├── moe200m_config.yaml        # training + hardware + budget config
│   └── tokenizer_48k_config.json  # 48k NTokenizer HF-compatible config
├── scripts/
│   ├── train_moe200m.py           # main training launch script
│   ├── preflight_check.py         # VRAM/RAM/vocab/corpus preflight
│   ├── monitor_resources.py       # VRAM/RAM/power monitor with ntfy alerts
│   └── validate_corpus.py         # token count, dedup, language purity
└── README_LAUNCH.md               # this file
```

Companion files (outside launch_package/):
* `moe200m_config.py`              # authoritative NeuratalConfig (importable)
* `NTokenizer/output/v0.4/ntokenizer-0.4-48k.ntok`  # trained 48k model
* `NTokenizer/output/v0.4/vocab.txt`                # 48k vocab
* `NTokenizer/output/v0.4/tokenizer.json`           # HF-compatible tokenizer

## Prerequisites

* Python 3.14, PyTorch 2.15.0+cu132, CUDA 13.2, RTX 4060 (7.625 GiB VRAM)
* NTokenizer Python bindings + native library (`NTokenizer/python/`,
  `NTokenizer/target/release/libneuratal_tokenizer.so`)
* Project Python venv active: `Team N/Projects/NTransformer/.venv/bin/python`

## 48k NTokenizer status

Trained and validated (925 MB available corpus; full 9.2B Phase-3 corpus
pending download — retrain once available). Output:
* `output/v0.4/ntokenizer-0.4-48k.ntok` — native model, 48,000 vocab
* `output/v0.4/vocab.txt`
* `output/v0.4/tokenizer.json`
* `output/v0.4/config.json`

**Blocker:** `<|mask|>` is NOT registered. The `ntokenizer train` CLI has no
`--special-tokens` flag (protected Rust component). Adding `<|mask|>` needs
CEO authorization to modify the training CLI. The model works without it;
`<|mask|>` can be added post-training if authorized.

## Before training (run first)

```bash
# 1. Preflight: VRAM < 6.8 GiB, RAM < 13 GiB, corpus exists, vocab matches
python launch_package/scripts/preflight_check.py \
    --corpus /path/to/phase3_corpus \
    --ntok-path NTokenizer/output/v0.4/ntokenizer-0.4-48k.ntok

# 2. Validate corpus (token count, dedup, language purity)
python launch_package/scripts/validate_corpus.py \
    --corpus /path/to/phase3_corpus

# 3. (Optional) Start resource monitor in a separate terminal
python launch_package/scripts/monitor_resources.py --interval 5
```

## Training

```bash
python launch_package/scripts/train_moe200m.py \
    --corpus /path/to/phase3_corpus \
    --out-dir checkpoints/moe200m \
    --steps 40000 \
    --device cuda
```

Training protocol: B=8, ga=1, ckpt=False, BF16, adamw_int8, T=512, cosine
scheduler + warmup (steps // 10), LR 3e-4, weight decay 0.1, grad clip 1.0.
Checkpoints every 500 steps, eval every 100 steps, log every 10 steps.
Resume with `--resume-from checkpoints/moe200m/ckpt-...`.

## Budget & stopping

* Target: 9.16B tokens (45 tok/param @ ~190M params), ~16.8 h wall
* Hard cap: 16.5 h total training (+20% overhead)
* The script stops at `--steps`; adjust steps to fit within the cap.
* Resource monitor pushes ntfy alerts on VRAM/RAM near-cap.

## Recovery

* Checkpoints are saved every 500 steps to `--out-dir`.
* Resume: `--resume-from <checkpoint-dir>`.
* If VRAM exceeds 6.8 GiB: reduce batch size or enable
  `gradient_checkpointing=True` in moe200m_config.py (re-measure throughput).

## Notes

* The config `d_model=1024, n_layers=24, n_heads=16` listed in the launch
  spec is NOT the verified 203.6M MoE 200M geometry. This package uses the
  measured Phase-2 config (D=512, L=16, H=8, E=16) which is verified to fit
  the 6.8 GiB VRAM cap and meet the 16.5 h ceiling. If you want the
  d_model=1024/L=24 geometry, re-run the Phase-2 benchmark protocol against
  it first (VRAM fit and throughput are unmeasured).
* `<|mask|>` is not registered (see blocker above).
