"""Punkt 4: QA z kontekstem – Encoder-only (ekstrakcyjne) vs Decoder-only (prompt) vs Encoder–Decoder (generatywne).
Metryki: Exact Match i F1 na poziomie tokenów (słów), maksimum po odpowiedziach referencyjnych."""
import time
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import config, common, metrics
from config import DEVICE, TASK_MODELS as TM
from data import QA_DATASET


@torch.inference_mode()
def extractive(tok, model, q, ctx, max_len=30):
    enc = tok(q, ctx, truncation="only_second", max_length=384, return_offsets_mapping=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    seq = enc.sequence_ids(0)
    out = model(**{k: v.to(DEVICE) for k, v in enc.items()})
    s, e = out.start_logits[0].cpu(), out.end_logits[0].cpu()
    idx = [i for i, sid in enumerate(seq) if sid == 1]
    best = (-1e9, idx[0], idx[0])
    for i in idx:
        for j in idx:
            if i <= j < i + max_len and float(s[i] + e[j]) > best[0]:
                best = (float(s[i] + e[j]), i, j)
    return ctx[offsets[best[1]][0]:offsets[best[2]][1]]


@torch.inference_mode()
def decoder_answer(tok, model, q, ctx):
    sys_msg = ("Answer the question using only the context. Reply with the shortest possible answer phrase "
               "copied from the context, in the language of the context. No full sentence, no explanation.")
    prompt = common.chat_prompt(tok, f"Context: {ctx}\nQuestion: {q}\nAnswer:", sys_msg)
    enc = tok(prompt, return_tensors="pt").to(DEVICE)
    out = model.generate(**enc, max_new_tokens=24, do_sample=False, repetition_penalty=1.0, pad_token_id=tok.eos_token_id)
    ans = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return (ans.splitlines() or [""])[0].strip().rstrip(".")


@torch.inference_mode()
def encdec_answer(tok, model, q, ctx):
    prompt = f"Answer the question based on the context, in a few words.\n\nContext: {ctx}\nQuestion: {q}"
    enc = tok(prompt, return_tensors="pt").to(DEVICE)
    out = model.generate(**enc, max_new_tokens=24, do_sample=False)
    return tok.decode(out[0], skip_special_tokens=True).strip()


def main():
    systems = {
        "Encoder-only (xlm-r squad2)": (TM["extractive_qa"], "qa", extractive),
        "Decoder-only (Qwen2.5-0.5B)": (TM["decoder_main"], "decoder", decoder_answer),
        "Encoder–Decoder (FLAN-T5)": (TM["gen_qa_encdec"], "encdec", encdec_answer),
    }
    rows = []
    for name, (hf_id, kind, fn) in systems.items():
        tok = common.load_tokenizer(hf_id); model = common.load_model(hf_id, kind)
        fn(tok, model, QA_DATASET[0][2], QA_DATASET[0][1])  # rozgrzewka
        for lang, ctx, q, golds in QA_DATASET:
            t0 = time.perf_counter(); pred = fn(tok, model, q, ctx); dt = time.perf_counter() - t0
            rows.append(dict(system=name, lang=lang, question=q, prediction=pred, gold=" | ".join(golds),
                             EM=metrics.exact_match(pred, golds, lang), F1=metrics.f1_score(pred, golds, lang),
                             time_s=dt))
        common.free(model)
    df = pd.DataFrame(rows); common.save_df(df, "qa_predictions.csv")
    overall = df.groupby("system")[["EM", "F1", "time_s"]].mean().assign(lang="all").reset_index()
    perlang = df.groupby(["system", "lang"])[["EM", "F1", "time_s"]].mean().reset_index()
    summ = pd.concat([overall, perlang]).round(3); common.save_df(summ, "qa_summary.csv"); print(summ.to_string(index=False))
    m = summ.melt(id_vars=["system", "lang"], value_vars=["EM", "F1"])
    g = sns.catplot(data=m, x="lang", y="value", hue="system", col="variable", kind="bar", height=4, aspect=1.2)
    g.set_axis_labels("język", "wartość"); plt.savefig(common.RESULTS / "qa_comparison.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    common.set_seed(); main()
