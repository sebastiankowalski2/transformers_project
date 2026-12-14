# Transformery: Encoder-only vs Decoder-only vs Encoder–Decoder

Projekt realizuje wszystkie 7 punktów zadania (PyTorch + Hugging Face Transformers, modele lokalne, CPU wystarczy).

## Instalacja i uruchomienie
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py            # całość (pełne pomiary)
python run_all.py --quick    # szybki test działania (mniej próbek/powtórzeń)
```
Pojedyncze punkty uruchamiasz osobno (np. `python exp5_attention.py --layers 2 9 --heads 0 3 7`).
Pierwsze uruchomienie pobiera modele (łącznie kilka GB). Opcjonalnie `BIELIK=1 python ...` dodaje Bielik-1.5B do porównań.
Wyniki (CSV/JSON/PNG/MD) trafiają do `results/`.

## Mapowanie na zadanie
| Pkt | Skrypt | Wyniki w `results/` |
|---|---|---|
| 1 Charakterystyka modeli | `exp1_models_info.py` | `models_info.md/csv` |
| 2 Tokenizacja (24 teksty PL/EN, 7 tokenizerów) | `exp2_tokenization.py` | `tokenization_*.csv/json`, `tokenization_fertility.png` |
| 3 Zadania architektur (po 15 przykładów × 6 zadań) | `exp3_tasks.py` | `task_*.csv` |
| 4 QA na wspólnym zadaniu (30 pytań, EM + F1) | `exp4_qa_compare.py` | `qa_predictions.csv`, `qa_summary.csv`, `qa_comparison.png` |
| 5 Self-/Multi-Head Attention | `exp5_attention.py` | `attn_*_heatmaps.png`, `attn_*_comparison.png`, `attention_summary.csv`, `attn_entropy_by_layer.png` |
| 6 Parametry generowania (OFAT + greedy vs sampling) | `exp6_generation.py` | `generation_*.csv/png`, `generation_samples_for_rating.csv` |
| 7 Wydajność, TTFT, tokens/s, KV-cache | `exp7_benchmark.py` | `benchmark_models.md/csv`, `benchmark_kv_cache.csv/png` |

Dane: `data.py`. Metryki: `metrics.py` (EM, F1 tokenowy, distinct-n, powtórzenia n-gramów, itd.).

## Modele
- **Encoder-only:** HerBERT-base, XLM-R-base, DistilBERT-multi. Zadania: MLM (te same + xlm-r), klasyfikacja sentymentu (`cardiffnlp/twitter-xlm-roberta-base-sentiment`), ekstrakcyjne QA (`deepset/xlm-roberta-base-squad2`).
- **Decoder-only:** Qwen2.5-0.5B-Instruct, GPT-2 (baseline), opcjonalnie Bielik-1.5B. Kontynuacja tekstu, pytania otwarte, QA z promptu.
- **Encoder–Decoder:** FLAN-T5-base, mT5-small (charakterystyka/benchmark), NLLB-200-600M i Marian opus-mt-pl-en (tłumaczenie), BART-large-CNN (streszczanie), FLAN-T5 (generatywne QA).

## Decyzje projektowe (do wspomnienia w raporcie)
- **Streszczanie jest po angielsku**: `bart-large-cnn` nie obsługuje polskiego. Oceniane: stopień kompresji i odsetek nowych bigramów (abstrakcyjność); jakość merytoryczną oceń ręcznie.
- **Tłumaczenie**: NLLB (EN↔PL) i Marian (PL→EN) z referencjami, metryki BLEU/chrF (`sacrebleu`).
- **QA (pkt 4)**: 15 pytań PL + 15 EN; wyniki raportowane łącznie i per język. Dopuszczamy kilka odpowiedzi referencyjnych (np. „Guido van Rossum”/„Guido van Rossuma”), bo polska fleksja karze modele ekstrakcyjne. T5 ma słownik bez polskich znaków diakrytycznych, więc spodziewaj się słabszych wyników FLAN-T5 na PL (to wniosek do zweryfikowania w wynikach, nie założenie).
- **TTFT** mierzony własnym `BaseStreamer` w momencie wybrania pierwszego *tokenu* (`common.TTFTStreamer`), nie pierwszego wyświetlonego fragmentu tekstu. Do porównywalności używany jest `min_new_tokens = max_new_tokens`.
- **Pomiary RAM**: każdy model w osobnym procesie; rozgrzewka przed pomiarem; ten sam sprzęt. Rozmiar na dysku = rozmiar zapisanych wag fp32.
- **Qwen ma w `generation_config` domyślnie `repetition_penalty=1.05`, `top_k=20`, `top_p=0.8`**: skrypty ustawiają wszystkie parametry jawnie, żeby OFAT był czysty.
- **Poprawność językowa/spójność/merytoryka**: część automatyczna (proxy: słowa kluczowe, udział znaków CJK, powtórzenia) + plik `generation_samples_for_rating.csv` do ręcznej oceny 1–5.
- **Attention**: domyślnie HerBERT (`attn_implementation="eager"`, wymagane do zwrócenia wag). Warstwy 2 i 9 (indeksy od 0), głowy 0/3/7; opcja `--bertviz`. W interpretacji pamiętaj, że wagi attention nie są pełnym wyjaśnieniem decyzji modelu.

## Szkielet raportu
1. Charakterystyka modeli (tabela z `models_info.md`) 2. Tokenizacja: płodność PL vs EN, UNK, tokeny specjalne 3. Wyniki 6 zadań z przykładami błędów 4. Tabela EM/F1 + analiza błędów 5. Heatmapy i wnioski (zmiana kontekstu, warstwy, głowy) 6. Wpływ parametrów generowania (tabela + ocena ręczna) 7. Tabela wydajności i wykres KV-cache.
