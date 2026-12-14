"""Wspólne narzędzia: ładowanie modeli, pomiar czasu/pamięci, TTFT."""
import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from transformers import (AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM,
                          AutoModelForQuestionAnswering, AutoModelForSeq2SeqLM,
                          AutoModelForSequenceClassification, AutoTokenizer)
from transformers.generation.streamers import BaseStreamer

import config

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

_CLASSES = {
    "encoder": AutoModel, "decoder": AutoModelForCausalLM, "encdec": AutoModelForSeq2SeqLM,
    "mlm": AutoModelForMaskedLM, "cls": AutoModelForSequenceClassification,
    "qa": AutoModelForQuestionAnswering,
}


def set_seed(seed: int = config.SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_tokenizer(hf_id, **kw):
    return AutoTokenizer.from_pretrained(hf_id, **kw)


def load_model(hf_id, kind, **kw):
    return _CLASSES[kind].from_pretrained(hf_id, **kw).to(config.DEVICE).eval()


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 2**20


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def dir_size_mb(path) -> float:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 2**20


def save_df(df: pd.DataFrame, name: str):
    p = RESULTS / name
    df.to_csv(p, index=False, encoding="utf-8")
    print(f"[zapisano] {p}")


def save_json(obj, name: str):
    p = RESULTS / name
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[zapisano] {p}")


def chat_prompt(tok, user: str, system: str | None = None) -> str:
    """Prompt w formacie czatu (jeśli tokenizer ma szablon), w przeciwnym razie surowy tekst."""
    if getattr(tok, "chat_template", None):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return user


class TTFTStreamer(BaseStreamer):
    """Mierzy czas do pierwszego WYGENEROWANEGO tokenu (nie fragmentu tekstu).

    generate() wywołuje put() najpierw z promptem (wywołanie nr 1 – ignorujemy),
    a potem po każdym wybranym tokenie.
    """
    def __init__(self):
        self.t0 = None; self.calls = 0; self.ttft = None; self.n_tokens = 0

    def put(self, value):
        now = time.perf_counter()
        self.calls += 1
        if self.calls == 1:
            return
        if self.ttft is None:
            self.ttft = now - self.t0
        self.n_tokens += int(value.numel())

    def end(self):
        pass


@torch.inference_mode()
def timed_generate(model, inputs: dict, **gen_kw):
    """Zwraca słownik z TTFT, czasem całkowitym i tokens/s dla jednego wywołania generate()."""
    st = TTFTStreamer()
    sync(); t0 = time.perf_counter(); st.t0 = t0
    model.generate(**inputs, streamer=st, **gen_kw)
    sync(); total = time.perf_counter() - t0
    n = st.n_tokens
    ttft = st.ttft if st.ttft is not None else float("nan")
    decode_tps = (n - 1) / (total - ttft) if n > 1 and total > ttft else float("nan")
    return dict(ttft_s=ttft, total_s=total, n_new=n, tps_overall=n / total, tps_decode=decode_tps)
