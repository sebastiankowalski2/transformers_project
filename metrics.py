"""Metryki i miary tekstowe (czysty Python, bez torch)."""
import collections
import re
import string

_PUNCT = set(string.punctuation) | set("„”“”’‘–—«»")


def normalize_answer(s: str, lang: str = "en") -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    if lang == "en":  # usuwanie przedimków wg SQuAD; dla polskiego pomijamy
        s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds, lang="en") -> float:
    p = normalize_answer(pred, lang)
    return float(any(p == normalize_answer(g, lang) for g in golds))


def _f1_single(pred, gold, lang):
    p = normalize_answer(pred, lang).split()
    g = normalize_answer(gold, lang).split()
    if not p or not g:
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def f1_score(pred, golds, lang="en") -> float:
    """F1 na poziomie tokenów (słów) – maksimum po odpowiedziach referencyjnych."""
    return max(_f1_single(pred, g, lang) for g in golds)


def ngrams(words, n):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def distinct_n(text: str, n: int) -> float:
    w = text.lower().split()
    ng = ngrams(w, n)
    return len(set(ng)) / len(ng) if ng else 0.0


def repetition_rate(text: str, n: int = 3) -> float:
    """Odsetek powtórzonych n-gramów słownych w obrębie jednego tekstu."""
    ng = ngrams(text.lower().split(), n)
    return 1 - len(set(ng)) / len(ng) if ng else 0.0


def cjk_ratio(text: str) -> float:
    """Proxy 'wycieku języka': udział znaków CJK (Qwen potrafi przełączać się na chiński)."""
    if not text:
        return 0.0
    return sum('\u4e00' <= c <= '\u9fff' for c in text) / len(text)


def keyword_hit(text: str, keywords) -> float:
    if not keywords:
        return float("nan")
    t = text.lower()
    return sum(k.lower() in t for k in keywords) / len(keywords)


def inter_sample_diversity(texts) -> float:
    """1 - średnie podobieństwo Jaccarda zbiorów słów między próbkami tego samego promptu."""
    sets = [set(t.lower().split()) for t in texts]
    sims = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = sets[i] | sets[j]
            sims.append(len(sets[i] & sets[j]) / len(u) if u else 1.0)
    return 1 - sum(sims) / len(sims) if sims else float("nan")


def novel_ngram_ratio(summary: str, source: str, n: int = 2) -> float:
    """Jak 'abstrakcyjne' jest streszczenie: odsetek bigramów nieobecnych w źródle."""
    s = set(ngrams(source.lower().split(), n))
    g = ngrams(summary.lower().split(), n)
    return sum(x not in s for x in g) / len(g) if g else 0.0
