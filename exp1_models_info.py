"""Punkt 1: charakterystyka modeli (parametry, warstwy, głowy, tokenizer, kontekst, pozycje)."""
import json
import pandas as pd
import config, common

POSITIONAL = {
    "bert": "absolutne, uczone", "xlm-roberta": "absolutne, uczone", "roberta": "absolutne, uczone",
    "distilbert": "absolutne, uczone", "gpt2": "absolutne, uczone",
    "qwen2": "RoPE (rotacyjne)", "llama": "RoPE (rotacyjne)", "mistral": "RoPE (rotacyjne)",
    "t5": "względne (relative position bias)", "mt5": "względne (relative position bias)",
    "bart": "absolutne, uczone", "marian": "sinusoidalne", "m2m_100": "sinusoidalne",
}

# Cel treningowy i zastosowania (wiedza z dokumentacji/artykułów modeli)
INFO = {
    "herbert-base": ("MLM (+ SSO w oryginale), polski korpus", "klasyfikacja, NER, QA, embeddingi dla PL"),
    "xlm-roberta-base": ("MLM, 100 języków (CC-100)", "klasyfikacja, NER, QA, transfer międzyjęzykowy"),
    "distilbert-multi": ("destylacja mBERT (MLM + destylacja)", "szybsza klasyfikacja/etykietowanie, 104 języki"),
    "qwen2.5-0.5b-instruct": ("przewidywanie następnego tokenu + instruction tuning", "czat, kontynuacja, QA, kod"),
    "gpt2": ("przewidywanie następnego tokenu (EN)", "generowanie tekstu, baseline"),
    "bielik-1.5b-instruct": ("następny token + instrukcje, PL", "polski czat, QA, generowanie"),
    "flan-t5-base": ("span corruption + instruction tuning (FLAN)", "QA, streszczanie, tłumaczenie, klasyfikacja jako text-to-text"),
    "mt5-small": ("span corruption, mC4 (101 języków)", "bazowy model text-to-text; wymaga fine-tuningu"),
}


def get(cfg, *names):
    for n in names:
        v = getattr(cfg, n, None)
        if v is not None:
            return v
    return None


def tokenizer_algo(tok):
    try:
        return json.loads(tok.backend_tokenizer.to_str())["model"]["type"]
    except Exception:
        return "n/d"


def main():
    rows = []
    for name, (hf_id, kind) in config.MODELS.items():
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(hf_id)
        tok = common.load_tokenizer(hf_id)
        model = common.load_model(hf_id, kind)
        n_params = sum(p.numel() for p in model.parameters())
        if cfg.is_encoder_decoder:
            enc = get(cfg, "num_layers", "encoder_layers"); dec = get(cfg, "num_decoder_layers", "decoder_layers")
            layers = f"{enc} (enc) + {dec} (dec)"
            heads = get(cfg, "num_heads", "encoder_attention_heads")
        else:
            layers = get(cfg, "num_hidden_layers", "n_layer", "num_layers")
            heads = get(cfg, "num_attention_heads", "n_head")
        maxpos = get(cfg, "max_position_embeddings", "n_positions", "n_ctx")
        if maxpos is None:
            maxpos = f"bez sztywnego limitu (trening: {tok.model_max_length if tok.model_max_length < 1e6 else 512})"
        obj, use = INFO.get(name, ("n/d", "n/d"))
        rows.append({
            "model": name, "hf_id": hf_id, "architektura": config.ARCH_NAMES[kind],
            "parametry_M": round(n_params / 1e6, 1), "warstwy": layers, "głowy_attention": heads,
            "hidden": get(cfg, "hidden_size", "d_model", "n_embd"),
            "tokenizer": f"{tok.__class__.__name__} ({tokenizer_algo(tok)})", "vocab": len(tok),
            "max_kontekst": maxpos, "kodowanie_pozycji": POSITIONAL.get(cfg.model_type, cfg.model_type),
            "cel_treningowy": obj, "zastosowania": use,
        })
        common.free(model)
    df = pd.DataFrame(rows)
    common.save_df(df, "models_info.csv")
    (common.RESULTS / "models_info.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    print(df.T.to_string())


if __name__ == "__main__":
    main()
