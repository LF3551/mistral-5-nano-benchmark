#!/usr/bin/env python3
"""Start llama-server once per setup, benchmark it, record load time, memory and power, stop it."""
import argparse, json, os, signal, subprocess, threading, time, urllib.request
from pathlib import Path

import bench

ROOT, CFG = bench.ROOT, bench.CFG
RESULTS = ROOT / "results"
LLAMA = ROOT / "llama.cpp" / "build" / "bin" / "llama-server"


def command(s):
    # The same flags as in llama-cpp-vs-vllm-benchmark, plus what the setup adds.
    return [str(c) for c in [
        LLAMA, "-m", ROOT / "models" / s["file"], "--alias", "bench", "--port", CFG["port"],
        "-ngl", "999", "-fa", "on", "--jinja", "-c", s.get("context", CFG["context"]),
        "-np", s.get("slots", CFG["slots"]), "-kvu", "--no-cache-prompt", "--cache-ram", "0", *s["extra"]]]


def gpu():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,power.draw",
                                   "--format=csv,noheader,nounits", "-i", "0"], text=True)
    return [float(x) for x in out.split(",")]


def rss_mib(pid):
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)) / 1024


def wait(proc, minutes=60):
    for _ in range(minutes * 30):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}, see its log")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{CFG['port']}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise RuntimeError("server did not become healthy")


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    time.sleep(10)


def run(s):
    out = RESULTS / f"{s['name']}.json"
    if out.exists():
        print("skip", s["name"], "(result exists)")
        return
    out.parent.mkdir(exist_ok=True)
    cmd = command(s)
    print("==", s["name"], "\n  ", " ".join(cmd), flush=True)
    # Read the file into the page cache first, so the load time does not measure the disk.
    subprocess.run(["cat", str(ROOT / "models" / s["file"])], stdout=subprocess.DEVNULL, check=True)
    samples, done = [], threading.Event()

    def sample():
        while not done.wait(1):
            samples.append(gpu())

    try:  # a server left over from an earlier run would be measured instead of this setup
        urllib.request.urlopen(f"http://127.0.0.1:{CFG['port']}/health", timeout=2)
        raise RuntimeError("the port is already in use by another server")
    except OSError:
        pass
    with open(out.with_suffix(".log"), "w") as log:
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait(proc)
            ready = time.time() - t0
            idle = gpu()[0]
            threading.Thread(target=sample, daemon=True).start()
            data = bench.run_all(f"http://127.0.0.1:{CFG['port']}", {**CFG, **s.get("override", {})}, s.get("only"))
            ram = rss_mib(proc.pid)
        finally:
            done.set()
            stop(proc)
    data.update(setup=s, command=cmd, ready_s=ready, vram_loaded_mib=idle, ram_rss_mib=ram,
                vram_peak_mib=max(x[0] for x in samples),
                power_median_w=sorted(x[1] for x in samples)[len(samples) // 2])
    out.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    failed = []
    for setup in CFG["setups"]:
        if a.only and setup["name"] not in a.only:
            continue
        try:
            run(setup)
        except Exception as e:  # keep the paid GPU busy with the remaining setups
            failed.append(setup["name"])
            print("FAILED", setup["name"], e, flush=True)
    print("failed:", failed or "none")
    print("RUN DONE")
