# Mistral 5 Nano on one 40 GB GPU

Mistral 5 Nano (95.2B parameters, 6.7B active) with llama.cpp on one NVIDIA A100 with 40 GB:
two GGUF builds, speed at five load levels, and quality on 400 MMLU-Pro questions.

Results and discussion: [Mistral 5 Nano on a 40 GB GPU](https://www.alekseialeinikov.com/en/blog/topics/ai/mistral-5-nano-40gb-gpu-benchmark-vram-speed-quality).

## Result

| Setup | Correct of 400 | Tokens/s, 1 client | Tokens/s, 32 clients |
|---|---:|---:|---:|
| Full weights (MXFP4, 55.8 GiB), experts in RAM | 327 | 46.8 | 141.8 |
| Small build (IQ2_M, 34.5 GiB), all on the GPU | 85 | 67.6 | 179.4 |

The small build hit the 2,048-token limit without an answer on 274 of 400 questions.
Speculative decoding (`--spec-type draft-mtp`) made both builds slower on this card.

## What it measures

1. **Speed** at 1, 4, 8, 16 and 32 clients: total tokens per second, time to first token.
   Every client sends a prompt of about 1,700 tokens and gets exactly 512 tokens back.
2. **Quality** on the first 400 questions of a fixed 1,000-question MMLU-Pro subset, limit of 2,048 output tokens.

Reasoning effort is `low` in every request. The client and the questions are the same as in
[llama-cpp-vs-vllm-benchmark](https://github.com/LF3551/llama-cpp-vs-vllm-benchmark), so the Qwen4 35B
results from that repository can be compared question by question.

## Run

`config.json` is sized for one NVIDIA GPU with 40 GB, 80 GB of RAM and 100 GB of free disk.
The image must contain the CUDA toolkit.

```bash
./setup.sh
python3 run.py
```

`setup.sh` builds llama.cpp at a pinned commit and downloads both GGUF files at a pinned revision.
`run.py` skips setups that already have a result, so it can be restarted. Server logs are in `results/`.

## Limits

- One GPU, one day after the model release, llama.cpp from the main branch. Not Mistral's own vLLM fork.
- The small build ran each speed level three times. The full build ran each level once.
- 400 questions show large gaps only.
