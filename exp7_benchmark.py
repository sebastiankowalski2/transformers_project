"""Punkt 7: wydajność (ładowanie, pamięć, dysk, czas, TTFT, tokens/s) + KV-cache on/off.
Każdy model mierzony w OSOBNYM procesie (czysty pomiar RAM).
python exp7_benchmark.py [--quick] [--skip-kv] [--skip-models]"""
import argparse, gc, json, subprocess, sys, tempfile, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import config, common
from common import RESULTS
from config import DEVICE
from data import TOKEN_TEXTS, BENCH_PROMPTS, SUMMARY_TEXTS

GEN_TOKENS = 64


def run_single(name, quick):
    hf_id, kind = config.MODELS[name]
    repeats = 1 if quick else 3
    base = common.rss_mb()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = common.load_model(hf_id, kind); tok = common.load_tokenizer(hf_id); common.sync()
    load_s = time.perf_counter() - t0
    ram_load = common.rss_mb() - base; peak = common.rss_mb()
    res = dict(model=name, arch=config.ARCH_NAMES[kind], params_M=sum(p.numel() for p in model.parameters()) / 1e6,
               load_s=load_s, ram_after_load_mb=ram_load, threads=torch.get_num_threads(), device=DEVICE)

    if kind == "encoder":
        encs = [tok(t, return_tensors="pt").to(DEVICE) for _, t in TOKEN_TEXTS]
        with torch.inference_mode():
            for e in encs[:3] * 2:  # rozgrzewka
                model(**e)
            times, ntok = [], 0
            for _ in range(repeats * 3):
                for e in encs:
                    common.sync(); t = time.perf_counter(); model(**e); common.sync()
                    times.append(time.perf_counter() - t); ntok += e["input_ids"].shape[1]
                    peak = max(peak, common.rss_mb())
        res.update(latency_s=float(np.mean(times)), input_tokens_per_s=ntok / sum(times))
    else:
        prefix = "summarize: " if kind == "encdec" else ""
        gk = dict(max_new_tokens=GEN_TOKENS, min_new_tokens=GEN_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id
                  if tok.pad_token_id is not None else tok.eos_token_id)
        encs = [tok(prefix + p, return_tensors="pt").to(DEVICE) for p in BENCH_PROMPTS]
        for _ in range(2):  # rozgrzewka
            common.timed_generate(model, dict(encs[0]), **{**gk, "max_new_tokens": 8, "min_new_tokens": 8})
        runs = []
        for _ in range(repeats):
            for e in encs:
                runs.append(common.timed_generate(model, dict(e), **gk)); peak = max(peak, common.rss_mb())
        d = pd.DataFrame(runs)
        res.update(latency_s=d.total_s.mean(), ttft_ms=d.ttft_s.mean() * 1000, tokens_per_s=d.tps_overall.mean(),
                   tokens_per_s_decode=d.tps_decode.mean(), gen_tokens=int(d.n_new.mean()))
    res["ram_peak_mb"] = peak
    if torch.cuda.is_available():
        res["vram_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
    with tempfile.TemporaryDirectory() as d:  # rozmiar na dysku (wagi fp32, safetensors)
        model.save_pretrained(d); res["disk_mb"] = common.dir_size_mb(d)
    common.save_json(res, f"bench_{name}.json")


def models_table(quick):
    for name in config.MODELS:
        print(f"--- {name}")
        subprocess.run([sys.executable, __file__, "--single", name] + (["--quick"] if quick else []), check=True)
    df = pd.DataFrame([json.loads((RESULTS / f"bench_{n}.json").read_text()) for n in config.MODELS]).round(2)
    common.save_df(df, "benchmark_models.csv")
    (RESULTS / "benchmark_models.md").write_text(df.to_markdown(index=False), encoding="utf-8"); print(df.to_string())


def kv_cache_experiment(quick):
    hf_id = config.MODELS["qwen2.5-0.5b-instruct"][0]
    tok = common.load_tokenizer(hf_id); model = common.load_model(hf_id, "decoder")
    ids = tok(" ".join(SUMMARY_TEXTS))["input_ids"]
    ctxs = [64, 256] if quick else [64, 256, 512, 1024]
    n_new, reps, rows = 32, (1 if quick else 2), []
    for use_cache in (True, False):
        for L in ctxs:
            x = (ids * (L // len(ids) + 1))[:L]
            inp = dict(input_ids=torch.tensor([x], device=DEVICE), attention_mask=torch.ones(1, L, dtype=torch.long, device=DEVICE))
            gk = dict(max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False, use_cache=use_cache, pad_token_id=tok.eos_token_id)
            common.timed_generate(model, inp, **{**gk, "max_new_tokens": 4, "min_new_tokens": 4})  # rozgrzewka
            for _ in range(reps):
                r = common.timed_generate(model, inp, **gk)
                rows.append(dict(use_cache=use_cache, context=L, **r)); print(rows[-1])
    df = pd.DataFrame(rows).groupby(["use_cache", "context"]).mean().reset_index().round(3)
    common.save_df(df, "benchmark_kv_cache.csv"); print(df.to_string())
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for uc, d in df.groupby("use_cache"):
        axs[0].plot(d.context, d.total_s, marker="o", label=f"KV-cache={uc}")
        axs[1].plot(d.context, d.tps_decode, marker="o", label=f"KV-cache={uc}")
    axs[0].set_ylabel(f"całkowity czas ({n_new} tokenów) [s]"); axs[1].set_ylabel("tokens/s (faza dekodowania)")
    for ax in axs:
        ax.set_xlabel("długość kontekstu wejściowego [tokeny]"); ax.legend(); ax.set_xscale("log", base=2)
    plt.tight_layout(); plt.savefig(RESULTS / "benchmark_kv_cache.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--single"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-kv", action="store_true"); ap.add_argument("--skip-models", action="store_true")
    a = ap.parse_args(); common.set_seed()
    if a.single:
        run_single(a.single, a.quick)
    else:
        print("Sprzęt:", DEVICE, "| wątki CPU:", torch.get_num_threads())
        if not a.skip_models:
            models_table(a.quick)
        if not a.skip_kv:
            kv_cache_experiment(a.quick)
