"""Konfiguracja: modele, urządzenie, ziarno losowości."""
import os
import torch

SEED = 42
DEVICE = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

# nazwa -> (id w Hugging Face, rodzaj: encoder | decoder | encdec)
MODELS = {
    "herbert-base":          ("allegro/herbert-base-cased", "encoder"),
    "xlm-roberta-base":      ("xlm-roberta-base", "encoder"),
    "distilbert-multi":      ("distilbert-base-multilingual-cased", "encoder"),
    "qwen2.5-0.5b-instruct": ("Qwen/Qwen2.5-0.5B-Instruct", "decoder"),
    "gpt2":                  ("gpt2", "decoder"),
    "flan-t5-base":          ("google/flan-t5-base", "encdec"),
    "mt5-small":             ("google/mt5-small", "encdec"),
}
if os.environ.get("BIELIK"):  # BIELIK=1 python ... -> dodaje polski model decoder-only
    MODELS["bielik-1.5b-instruct"] = ("speakleash/Bielik-1.5B-v3.0-Instruct", "decoder")

# Checkpointy dostrojone do zadań
TASK_MODELS = {
    "mlm_pl":        "allegro/herbert-base-cased",
    "mlm_xlmr":      "xlm-roberta-base",
    "mlm_distil":    "distilbert-base-multilingual-cased",
    "cls":           "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    "extractive_qa": "deepset/xlm-roberta-base-squad2",
    "mt_nllb":       "facebook/nllb-200-distilled-600M",
    "mt_pl_en":      "Helsinki-NLP/opus-mt-pl-en",
    "summarize":     "facebook/bart-large-cnn",
    "gen_qa_encdec": "google/flan-t5-base",
    "decoder_main":  "Qwen/Qwen2.5-0.5B-Instruct",
}

ARCH_NAMES = {"encoder": "Encoder-only", "decoder": "Decoder-only", "encdec": "Encoder–Decoder"}
