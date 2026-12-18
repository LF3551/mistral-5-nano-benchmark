#!/usr/bin/env bash
# Run once on a fresh machine with one NVIDIA A100 40 GB, the CUDA toolkit, git, cmake, 80 GB of RAM and 110 GB of free disk.
set -euo pipefail
cd "$(dirname "$0")"
LLAMA_COMMIT="${LLAMA_COMMIT:-752103e9522e2b61f4b71d76f96d0487a1cadb87}"   # master with NemoChonk support (#35028) and built-in MTP (#35052)
GGUF_REVISION="${GGUF_REVISION:-5b23cecc099385045e5a93341377e3996b42a536}"

if [ ! -x llama.cpp/build/bin/llama-server ]; then
  [ -d llama.cpp ] || git clone https://github.com/ggml-org/llama.cpp
  git -C llama.cpp checkout -q "$LLAMA_COMMIT"
  cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release > build.log 2>&1
  cmake --build llama.cpp/build --target llama-server -j "$(nproc)" >> build.log 2>&1
fi
echo "BUILD DONE"

pip install -q huggingface_hub pyarrow
GGUF_REVISION="$GGUF_REVISION" python3 - <<'PY'
import os
from huggingface_hub import hf_hub_download
for f in ("NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf", "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"):
    print("downloading", f, flush=True)
    hf_hub_download("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", f, revision=os.environ["GGUF_REVISION"], local_dir="models")
PY

mkdir -p results
{ nvidia-smi; llama.cpp/build/bin/llama-server --version; git -C llama.cpp rev-parse HEAD; ls -l models/*.gguf; free -g; } 2>&1 | tee results/versions.txt
echo "SETUP DONE"
