"""Punkt 2: tokenizacja 24 fragmentów PL/EN dla każdego modelu."""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import config, common
from data import TOKEN_TEXTS


def main():
    rows, dump, special = [], {}, {}
    for name, (hf_id, _) in config.MODELS.items():
        tok = common.load_tokenizer(hf_id)
        unk = tok.unk_token_id
        special[name] = {
            "klasa": tok.__class__.__name__, "vocab": len(tok),
            "tokeny_specjalne": {k: str(v) for k, v in tok.special_tokens_map.items()
                                 if k != "additional_special_tokens"},
            "n_additional_special": len(tok.special_tokens_map.get("additional_special_tokens", [])),
            "dodawane_przy_kodowaniu('a')": tok.convert_ids_to_tokens(tok("a")["input_ids"]),
        }
        for i, (lang, text) in enumerate(TOKEN_TEXTS):
            toks = tok.tokenize(text)
            ids = tok.convert_tokens_to_ids(toks)
            n_words = len(text.split())
            rows.append(dict(model=name, id=i, lang=lang, text=text, n_words=n_words,
                             n_tokens=len(toks), n_with_special=len(tok(text)["input_ids"]),
                             tokens_per_word=len(toks) / n_words,
                             n_unk=sum(1 for x in ids if unk is not None and x == unk)))
            dump.setdefault(name, []).append(dict(id=i, lang=lang, text=text, tokens=toks, ids=ids))
        print(f"\n=== {name} ===  przykład: {TOKEN_TEXTS[1][1]}")
        print(dump[name][1]["tokens"]); print(dump[name][1]["ids"])
        print("specjalne:", special[name]["tokeny_specjalne"])

    df = pd.DataFrame(rows)
    common.save_df(df, "tokenization_counts.csv")
    common.save_json(dump, "tokenization_tokens_ids.json")
    common.save_json(special, "tokenization_special_tokens.json")

    pivot = df.pivot_table(index=["id", "lang", "text"], columns="model", values="n_tokens")
    print("\nLiczba tokenów (te same teksty):\n", pivot.to_string())
    summ = df.groupby(["model", "lang"]).agg(tokens_per_word=("tokens_per_word", "mean"),
                                             n_unk=("n_unk", "sum")).reset_index()
    print("\nPL vs EN (tokeny/słowo, liczba UNK):\n", summ.to_string(index=False))
    common.save_df(summ, "tokenization_pl_vs_en.csv")

    plt.figure(figsize=(9, 4.5))
    sns.barplot(data=summ, x="model", y="tokens_per_word", hue="lang")
    plt.xticks(rotation=30, ha="right"); plt.ylabel("średnio tokenów na słowo")
    plt.title("Płodność tokenizera: polski vs angielski"); plt.tight_layout()
    plt.savefig(common.RESULTS / "tokenization_fertility.png", dpi=150)


if __name__ == "__main__":
    main()
