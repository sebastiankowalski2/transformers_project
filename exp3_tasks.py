"""Punkt 3: dwa zadania dla każdej architektury (po 15 przykładów).
Użycie: python exp3_tasks.py [--only mlm cls continuation open_qa translation summarization]"""
import argparse, time
import pandas as pd
import torch
import config, common, metrics
from common import RESULTS
from config import DEVICE, TASK_MODELS as TM
import data

CLEAN = ("▁", "</w>", "Ġ", "##")


def _clean(t):
    for c in CLEAN:
        t = t.replace(c, "")
    return t.strip().lower()


@torch.inference_mode()
def run_mlm():
    rows = []
    for key in ("mlm_pl", "mlm_xlmr", "mlm_distil"):
        tok = common.load_tokenizer(TM[key]); model = common.load_model(TM[key], "mlm")
        for lang, text, gold in data.MLM_EXAMPLES:
            if key == "mlm_pl" and lang == "en":
                continue  # HerBERT jest modelem polskim
            enc = tok(text.replace("[MASK]", tok.mask_token), return_tensors="pt").to(DEVICE)
            pos = (enc["input_ids"][0] == tok.mask_token_id).nonzero()[0, 0]
            probs = model(**enc).logits[0, pos].softmax(-1)
            p, idx = probs.topk(5)
            top = [_clean(t) for t in tok.convert_ids_to_tokens(idx.tolist())]
            rows.append(dict(model=key, lang=lang, text=text, gold=gold, top5=top,
                             probs=[round(x, 3) for x in p.tolist()],
                             top1_hit=top[0] == gold, top5_hit=gold in top))
        common.free(model)
    df = pd.DataFrame(rows); common.save_df(df, "task_mlm.csv")
    print(df.groupby(["model", "lang"])[["top1_hit", "top5_hit"]].mean())


@torch.inference_mode()
def run_cls():
    tok = common.load_tokenizer(TM["cls"]); model = common.load_model(TM["cls"], "cls")
    id2l = {i: (l.lower() if not l.upper().startswith("LABEL_") else ["negative", "neutral", "positive"][i])
            for i, l in model.config.id2label.items()}
    rows = []
    for lang, text, gold in data.CLS_EXAMPLES:
        enc = tok(text, return_tensors="pt").to(DEVICE)
        pr = model(**enc).logits[0].softmax(-1)
        k = int(pr.argmax())
        rows.append(dict(lang=lang, text=text, gold=gold, pred=id2l[k], conf=round(float(pr[k]), 3),
                         correct=id2l[k] == gold))
    df = pd.DataFrame(rows); common.save_df(df, "task_classification.csv")
    print(df.groupby("lang")["correct"].mean(), "\nAccuracy:", df["correct"].mean())


@torch.inference_mode()
def run_continuation():
    rows = []
    for name in ("qwen2.5-0.5b-instruct", "gpt2"):
        hf_id = config.MODELS[name][0]
        tok = common.load_tokenizer(hf_id); model = common.load_model(hf_id, "decoder")
        for i, (lang, prompt) in enumerate(data.CONTINUATION_PROMPTS):
            common.set_seed(config.SEED + i)
            enc = tok(prompt, return_tensors="pt").to(DEVICE)  # surowy tekst, bez szablonu czatu
            out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.7, top_p=0.9,
                                 top_k=50, repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
            rows.append(dict(model=name, lang=lang, prompt=prompt,
                             continuation=tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)))
        common.free(model)
    df = pd.DataFrame(rows); common.save_df(df, "task_continuation.csv")
    print(df[["model", "prompt", "continuation"]].to_string())


@torch.inference_mode()
def run_open_qa():
    tok = common.load_tokenizer(TM["decoder_main"]); model = common.load_model(TM["decoder_main"], "decoder")
    rows = []
    for lang, q, kws in data.OPEN_QA:
        enc = tok(common.chat_prompt(tok, q, "Odpowiadaj zwięźle, w języku pytania."), return_tensors="pt").to(DEVICE)
        out = model.generate(**enc, max_new_tokens=150, do_sample=False, repetition_penalty=1.0,
                             pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        rows.append(dict(lang=lang, question=q, answer=ans, keyword_hit=metrics.keyword_hit(ans, kws)))
    df = pd.DataFrame(rows); common.save_df(df, "task_open_qa.csv")
    print(df.groupby("lang")["keyword_hit"].mean())


def _nllb(tok, model, texts, src, tgt):
    tok.src_lang = src
    out_all = []
    for i in range(0, len(texts), 8):
        enc = tok(texts[i:i + 8], return_tensors="pt", padding=True).to(DEVICE)
        out = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(tgt),
                             num_beams=4, max_new_tokens=128)
        out_all += tok.batch_decode(out, skip_special_tokens=True)
    return out_all


@torch.inference_mode()
def run_translation():
    en = [p[0] for p in data.TRANSLATION_PAIRS]; pl = [p[1] for p in data.TRANSLATION_PAIRS]
    tok = common.load_tokenizer(TM["mt_nllb"], src_lang="eng_Latn"); model = common.load_model(TM["mt_nllb"], "encdec")
    systems = {"nllb EN→PL": (_nllb(tok, model, en, "eng_Latn", "pol_Latn"), pl, en),
               "nllb PL→EN": (_nllb(tok, model, pl, "pol_Latn", "eng_Latn"), en, pl)}
    common.free(model)
    t2 = common.load_tokenizer(TM["mt_pl_en"]); m2 = common.load_model(TM["mt_pl_en"], "encdec")
    enc = t2(pl, return_tensors="pt", padding=True).to(DEVICE)
    systems["marian PL→EN"] = (t2.batch_decode(m2.generate(**enc, num_beams=4, max_new_tokens=128),
                                               skip_special_tokens=True), en, pl)
    rows, summ = [], []
    try:
        import sacrebleu
    except ImportError:
        sacrebleu = None
    for name, (hyp, ref, src) in systems.items():
        for s, h, r in zip(src, hyp, ref):
            rows.append(dict(system=name, source=s, hypothesis=h, reference=r))
        if sacrebleu:
            summ.append(dict(system=name, BLEU=round(sacrebleu.corpus_bleu(hyp, [ref]).score, 2),
                             chrF=round(sacrebleu.corpus_chrf(hyp, [ref]).score, 2)))
    common.save_df(pd.DataFrame(rows), "task_translation.csv")
    if summ:
        common.save_df(pd.DataFrame(summ), "task_translation_scores.csv"); print(pd.DataFrame(summ))


@torch.inference_mode()
def run_summarization():
    tok = common.load_tokenizer(TM["summarize"]); model = common.load_model(TM["summarize"], "encdec")
    rows = []
    for text in data.SUMMARY_TEXTS:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=1024).to(DEVICE)
        out = model.generate(**enc, num_beams=4, min_length=15, max_length=80, no_repeat_ngram_size=3)
        s = tok.decode(out[0], skip_special_tokens=True)
        rows.append(dict(source=text, summary=s, compression=round(len(s.split()) / len(text.split()), 2),
                         novel_bigrams=round(metrics.novel_ngram_ratio(s, text), 2)))
    df = pd.DataFrame(rows); common.save_df(df, "task_summarization.csv")
    print(df[["summary", "compression", "novel_bigrams"]].to_string())


TASKS = {"mlm": run_mlm, "cls": run_cls, "continuation": run_continuation,
         "open_qa": run_open_qa, "translation": run_translation, "summarization": run_summarization}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*", choices=TASKS, default=list(TASKS))
    for t in ap.parse_args().only:
        print(f"\n########## {t} ##########"); common.set_seed(); TASKS[t]()
