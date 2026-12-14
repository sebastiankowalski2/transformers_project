"""Punkt 5: wizualizacja self-attention / multi-head attention (domyślnie HerBERT).
Indeksy warstw i głów liczone od 0.  python exp5_attention.py --layers 2 9 --heads 0 3 7"""
import argparse, re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import common
from common import RESULTS
from config import DEVICE
from data import ATTENTION_PAIRS


def clean(t):
    return t.replace("</w>", "").replace("▁", "").replace("##", "") or t


@torch.inference_mode()
def get_attention(tok, model, text):
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")[0].tolist()
    out = model(**{k: v.to(DEVICE) for k, v in enc.items()}, output_attentions=True)
    attn = torch.stack(out.attentions).squeeze(1).cpu()  # [warstwy, głowy, T, T]
    return attn, [clean(t) for t in tok.convert_ids_to_tokens(enc["input_ids"][0])], offs, out.attentions


def word_idx(text, word, offs):
    m = re.search(rf"\b{re.escape(word)}\b", text)
    return [i for i, (a, b) in enumerate(offs) if b > a and a < m.end() and b > m.start()]


def entropy(p):
    p = p / p.sum()
    return float(-(p * np.log(p + 1e-12)).sum())


def main(a):
    from transformers import AutoModel
    tok = common.load_tokenizer(a.model)
    model = AutoModel.from_pretrained(a.model, attn_implementation="eager").to(DEVICE).eval()
    rows, ent_curves = [], {}
    for pair in ATTENTION_PAIRS:
        fig_cmp, axs = plt.subplots(1, 2, figsize=(13, 3.5))
        for si, s in enumerate(pair["sentences"]):
            attn, toks, offs, raw = get_attention(tok, model, s["text"])
            tgt = word_idx(s["text"], s["target"], offs)
            # --- heatmapy: wiersze = warstwy, kolumny = głowy ---
            fig, ax = plt.subplots(len(a.layers), len(a.heads), figsize=(4.6 * len(a.heads), 4.2 * len(a.layers)))
            ax = np.atleast_2d(ax)
            for r, L in enumerate(a.layers):
                for c, H in enumerate(a.heads):
                    sns.heatmap(attn[L, H].numpy(), xticklabels=toks, yticklabels=toks, cmap="viridis",
                                vmin=0, vmax=1, cbar=(c == len(a.heads) - 1), ax=ax[r, c], square=True)
                    ax[r, c].set_title(f"warstwa {L}, głowa {H}", fontsize=10)
                    ax[r, c].tick_params(labelsize=7)
            fig.suptitle(f"[{pair['name']}] „{s['text']}”", y=1.0)
            fig.tight_layout(); fig.savefig(RESULTS / f"attn_{pair['name']}_s{si + 1}_heatmaps.png", dpi=130); plt.close(fig)
            # --- uwaga od tokenu docelowego, średnia po głowach ---
            for L in a.layers:
                row = attn[L].mean(0)[tgt].mean(0).numpy()  # rozkład uwagi tokenu docelowego
                top = [toks[i] for i in np.argsort(-row)[:4]]
                focus_idx = sum((word_idx(s["text"], w, offs) for w in s["focus"]), [])
                rows.append(dict(pair=pair["name"], sentence=s["text"], target=s["target"], layer=L,
                                 top_attended=top, focus_mass=round(float(row[focus_idx].sum()), 3),
                                 entropy=round(entropy(row), 3)))
                if L == a.layers[-1]:
                    axs[si].bar(range(len(toks)), row); axs[si].set_xticks(range(len(toks)))
                    axs[si].set_xticklabels(toks, rotation=60, fontsize=8)
                    axs[si].set_title(f"„{s['target']}” → tokeny (warstwa {L}, średnia z głów)\n{s['text']}", fontsize=9)
            # entropia uwagi tokenu docelowego w każdej warstwie
            ent_curves[(pair["name"], si)] = [entropy(attn[L].mean(0)[tgt].mean(0).numpy()) for L in range(attn.shape[0])]
            if a.bertviz:
                try:
                    from bertviz import head_view
                    html = head_view(raw, toks, html_action="return")
                    (RESULTS / f"bertviz_{pair['name']}_s{si + 1}.html").write_text(html.data, encoding="utf-8")
                except Exception as e:
                    print("BertViz pominięty:", e)
        fig_cmp.tight_layout(); fig_cmp.savefig(RESULTS / f"attn_{pair['name']}_comparison.png", dpi=130); plt.close(fig_cmp)
    df = pd.DataFrame(rows); common.save_df(df, "attention_summary.csv"); print(df.to_string())
    plt.figure(figsize=(7, 4))
    for (name, si), curve in ent_curves.items():
        plt.plot(curve, label=f"{name} s{si + 1}", linestyle="-" if si == 0 else "--")
    plt.xlabel("warstwa"); plt.ylabel("entropia rozkładu uwagi tokenu docelowego"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(RESULTS / "attn_entropy_by_layer.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allegro/herbert-base-cased")
    ap.add_argument("--layers", type=int, nargs=2, default=[2, 9])
    ap.add_argument("--heads", type=int, nargs="+", default=[0, 3, 7])
    ap.add_argument("--bertviz", action="store_true")
    main(ap.parse_args())
