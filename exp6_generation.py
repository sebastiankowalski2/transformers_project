"""Punkt 6: wpływ parametrów generowania (OFAT: jeden parametr naraz) + greedy vs sampling.
python exp6_generation.py [--model qwen2.5-0.5b-instruct] [--quick]"""
import argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import config, common, metrics
from config import DEVICE
from data import GEN_PROMPTS

BASE = dict(do_sample=True, temperature=0.7, top_k=50, top_p=0.9, max_new_tokens=100, repetition_penalty=1.0)
GRID = {"temperature": [0.2, 0.7, 1.2], "top_k": [10, 30, 50], "top_p": [0.5, 0.9, 1.0],
        "max_new_tokens": [50, 100, 200], "repetition_penalty": [1.0, 1.2, 1.5]}
GREEDY = dict(do_sample=False, max_new_tokens=100, repetition_penalty=1.0)  # jawnie 1.0 – generation_config Qwena ma 1.05


@torch.inference_mode()
def gen(model, tok, prompt, cfg, seed):
    enc = tok(common.chat_prompt(tok, prompt), return_tensors="pt").to(DEVICE)
    torch.manual_seed(seed)
    out = model.generate(**enc, pad_token_id=tok.eos_token_id, **cfg)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def evaluate(model, tok, cfg, prompts, n, cache, tag, store):
    key = json.dumps(cfg, sort_keys=True)
    if key in cache:
        return cache[key]
    recs, div = [], []
    for pi, (prompt, kws) in enumerate(prompts):
        texts = [gen(model, tok, prompt, cfg, config.SEED + s) for s in range(n)]
        div.append(metrics.inter_sample_diversity(texts))
        for s, t in enumerate(texts):
            store.append(dict(config=tag, prompt_id=pi, sample=s, text=t,
                              ocena_poprawnosc_jezykowa="", ocena_spojnosc="", ocena_merytoryka=""))
            recs.append(dict(len_tokens=len(tok(t)["input_ids"]), len_words=len(t.split()),
                             distinct1=metrics.distinct_n(t, 1), distinct2=metrics.distinct_n(t, 2),
                             rep3=metrics.repetition_rate(t, 3), cjk=metrics.cjk_ratio(t),
                             keyword_hit=metrics.keyword_hit(t, kws)))
    r = pd.DataFrame(recs).mean(numeric_only=True).to_dict()
    r["inter_sample_diversity"] = float(np.nanmean(div))
    cache[key] = r
    return r


def main(a):
    prompts = GEN_PROMPTS[:2] if a.quick else GEN_PROMPTS
    n = 2 if a.quick else 3
    hf_id = config.MODELS[a.model][0]
    tok = common.load_tokenizer(hf_id); model = common.load_model(hf_id, "decoder")
    rows, store, cache = [], [], {}
    for param, values in GRID.items():
        for v in values:
            r = evaluate(model, tok, {**BASE, param: v}, prompts, n, cache, f"{param}={v}", store)
            rows.append(dict(param=param, value=v, **r)); print(param, v, {k: round(x, 3) for k, x in r.items()})
    df = pd.DataFrame(rows); common.save_df(df, "generation_ofat.csv")

    # greedy vs sampling (greedy: sprawdzamy też determinizm – dwa uruchomienia)
    g1 = [gen(model, tok, p, GREEDY, 0) for p, _ in prompts]; g2 = [gen(model, tok, p, GREEDY, 1) for p, _ in prompts]
    print("Greedy deterministyczny:", g1 == g2)
    greedy = evaluate(model, tok, GREEDY, prompts, 1, {}, "greedy", store)
    sampling = evaluate(model, tok, BASE, prompts, n, {}, "sampling(base)", store)
    gs = pd.DataFrame([dict(mode="greedy", **greedy), dict(mode="sampling", **sampling)])
    common.save_df(gs, "generation_greedy_vs_sampling.csv"); print(gs.T)
    common.save_df(pd.DataFrame(store), "generation_samples_for_rating.csv")  # do ręcznej oceny 1–5

    fig, axs = plt.subplots(2, len(GRID), figsize=(4 * len(GRID), 6))
    for c, param in enumerate(GRID):
        d = df[df.param == param]
        for m in ("distinct2", "rep3", "inter_sample_diversity", "cjk"):
            axs[0, c].plot(d.value.astype(str), d[m], marker="o", label=m)
        axs[0, c].set_title(param); axs[0, c].set_ylim(0, 1.05)
        axs[1, c].plot(d.value.astype(str), d.len_tokens, marker="o", color="k"); axs[1, c].set_ylabel("tokeny")
    axs[0, 0].legend(fontsize=7); plt.tight_layout(); plt.savefig(common.RESULTS / "generation_ofat.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="qwen2.5-0.5b-instruct", choices=list(config.MODELS))
    ap.add_argument("--quick", action="store_true"); main(ap.parse_args())
