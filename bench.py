#!/usr/bin/env python3
"""Speed and quality against an OpenAI-compatible server. Standard library only.

The client, the prompts and the questions are the ones from llama-cpp-vs-vllm-benchmark,
so the numbers can be compared with that run on the same GPU.
"""
import argparse, http.client, json, random, re, statistics, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent
CFG = json.loads((ROOT / "config.json").read_text())
WORDS = ("river stone market window garden engine paper silver train bridge cloud forest signal "
         "letter harbor winter copper ladder mirror planet basket candle desert anchor violet "
         "timber saddle lantern meadow pocket ribbon tunnel velvet whistle orchard granite").split()


def chat(base, prompt, max_tokens, ignore_eos=False):
    """Stream one request. Returns text, token counts and timings."""
    url = urllib.parse.urlparse(base)
    body = {"model": "bench", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "seed": 1, **CFG["request"]}
    if ignore_eos:
        body["ignore_eos"] = True
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=3600)
    start = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    res = conn.getresponse()
    if res.status != 200:
        raise RuntimeError(f"HTTP {res.status}: {res.read()[:500]!r}")
    text, thinking, usage, finish, first = [], 0, None, None, None
    for raw in res:
        line = raw.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        event = json.loads(line[5:])
        if event.get("error"):
            raise RuntimeError(event["error"])
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            piece = delta.get("content") or ""
            hidden = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if (piece or hidden) and first is None:
                first = time.perf_counter()
            text.append(piece)
            thinking += len(hidden)
            finish = choice.get("finish_reason") or finish
    end = time.perf_counter()
    conn.close()
    if not usage or first is None:
        raise RuntimeError("stream ended without tokens or usage")
    return {"text": "".join(text), "thinking_chars": thinking, "finish": finish, "start": start,
            "first": first, "end": end, "prompt_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"]}


def filler(rng, words):
    return " ".join(rng.choice(WORDS) for _ in range(words))


def speed(base, opt):
    rows = []
    chat(base, "Say hello.", 16)  # warm-up
    for clients in opt["concurrency"]:
        for rnd in range(opt["rounds"]):
            # A unique start per request: a cached prefix cannot help.
            prompts = [f"Request {clients}-{rnd}-{i}. Write a long story that uses these words: "
                       + filler(random.Random(f"{clients}-{rnd}-{i}"), opt["prompt_words"])
                       for i in range(clients)]
            with ThreadPoolExecutor(clients) as pool:
                done = list(pool.map(lambda p: chat(base, p, opt["output_tokens"], True), prompts))
            wall = max(d["end"] for d in done) - min(d["start"] for d in done)
            rows.append({
                "clients": clients, "round": rnd, "prompt_tokens": done[0]["prompt_tokens"],
                "short_outputs": sum(d["output_tokens"] != opt["output_tokens"] for d in done),
                "total_tok_s": sum(d["output_tokens"] for d in done) / wall,
                "ttft_s": statistics.median(d["first"] - d["start"] for d in done),
                "decode_tok_s": statistics.median(
                    (d["output_tokens"] - 1) / (d["end"] - d["first"]) for d in done),
            })
            print("speed", json.dumps(rows[-1]), flush=True)
    return rows


def questions(opt):
    path = ROOT / "data" / f"mmlu-pro-{opt['questions']}-{opt['seed']}.json"
    if path.exists():
        return json.loads(path.read_text())
    # Needs huggingface_hub and pyarrow once; the questions are then kept in data/.
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download("TIGER-Lab/MMLU-Pro", repo_type="dataset", allow_patterns=["data/test*"]))
    rows = [r for f in sorted(folder.glob("data/test*.parquet")) for r in pq.read_table(f).to_pylist()]
    blocks = random.Random(opt["seed"]).sample(range(len(rows) // opt["block"]), opt["questions"] // opt["block"])
    items = [r for b in sorted(blocks) for r in rows[b * opt["block"]:(b + 1) * opt["block"]]]
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(items))
    return items


def pick(text):
    found = re.findall(r"answer is:?\s*\**\(?([A-J])\b", text, re.I)
    return found[-1].upper() if found else None


def quality(base, opt):
    def ask(q):
        options = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(q["options"]))
        prompt = (f"{q['question']}\n\n{options}\n\nThink step by step, then finish with exactly "
                  "this sentence: The answer is (X).")
        r = chat(base, prompt, opt["max_tokens"])
        return {"id": q["question_id"], "category": q["category"], "gold": q["answer"],
                "got": pick(r["text"]), "ok": pick(r["text"]) == q["answer"],
                "cut": r["finish"] == "length", "thinking_chars": r["thinking_chars"],
                "output_tokens": r["output_tokens"]}
    items = questions(opt)[:opt.get("limit")]
    with ThreadPoolExecutor(opt["concurrency"]) as pool:
        out = list(pool.map(ask, items))
    print("quality", sum(o["ok"] for o in out), "/", len(out), "cut", sum(o["cut"] for o in out), flush=True)
    return out


def run_all(base, cfg, only=None):
    probe = chat(base, "What is 2 + 2? Reply with one number.", 256)
    if "4" not in probe["text"]:
        raise RuntimeError(f"smoke test failed: {probe}")
    tests = {"speed": speed, "quality": quality}
    out = {k: test(base, cfg[k]) for k, test in tests.items() if not only or k in only}
    out["smoke"] = {k: probe[k] for k in ("text", "thinking_chars", "output_tokens")}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=f"http://127.0.0.1:{CFG['port']}")
    ap.add_argument("--prompt", default="What is 2 + 2? Reply with one number.")
    a = ap.parse_args()
    r = chat(a.base, a.prompt, 512)
    print(json.dumps({k: r[k] for k in ("text", "thinking_chars", "finish", "prompt_tokens", "output_tokens")}))
