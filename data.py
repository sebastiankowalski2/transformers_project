"""Wszystkie zbiory danych używane w eksperymentach (PL/EN)."""

# ---------- 2. Tokenizacja: 24 fragmenty (lang, tekst) ----------
TOKEN_TEXTS = [
    ("pl", "Warszawa jest stolicą Polski."),
    ("pl", "Zażółć gęślą jaźń."),
    ("pl", "Sztuczna inteligencja zmienia sposób, w jaki pracujemy i uczymy się."),
    ("pl", "Pacjent otrzymał 2,5 mg ramiprilu dwa razy dziennie."),
    ("pl", "Rozporządzenie Ministra Zdrowia z dnia 12.03.2021 r. weszło w życie 1 kwietnia 2021."),
    ("pl", "Nieproporcjonalnie wysokie koszty ubezpieczeniowe spowodowały niezadowolenie obywateli."),
    ("pl", "Mechanizm self-attention oblicza macierz Q·Kᵀ/√d_k."),
    ("pl", "Napisz do mnie na jan.kowalski@example.pl lub zadzwoń: +48 600 123 456."),
    ("pl", "Cena wynosi 1 299,99 zł (w tym 23% VAT)."),
    ("pl", "Transformery wykorzystują wielogłowicową uwagę i kodowanie pozycyjne."),
    ("pl", "Dźwiękonaśladowczy wyraz „chrząszcz” brzmi w trzcinie w Szczebrzeszynie."),
    ("pl", "Algorytm ma złożoność O(n²), a pamięć rośnie liniowo."),
    ("en", "Warsaw is the capital of Poland."),
    ("en", "Artificial intelligence is changing the way we work and learn."),
    ("en", "The patient received 2.5 mg of ramipril twice daily."),
    ("en", "The regulation entered into force on 04/01/2021 (see Art. 12, §3)."),
    ("en", "The self-attention mechanism computes softmax(QKᵀ/√d_k)V."),
    ("en", "Contact me at john.smith@example.com or call +1 (555) 123-4567."),
    ("en", "The price is $1,299.99 (incl. 23% VAT)."),
    ("en", "Antidisestablishmentarianism is a notoriously long word."),
    ("en", "Transformers use multi-head attention and positional encoding."),
    ("en", "The algorithm has O(n^2) complexity, while memory grows linearly."),
    ("en", "He said: “It's 5 o'clock; let's go!” — and left."),
    ("en", "def forward(self, x): return self.fc(x)  # linear layer"),
]

# ---------- 3a. Masked Language Modeling: (lang, tekst z [MASK], oczekiwane słowo) ----------
MLM_EXAMPLES = [
    ("pl", "Warszawa jest stolicą [MASK].", "polski"),
    ("pl", "Kraków leży nad rzeką [MASK].", "wisłą"),
    ("pl", "Woda wrze w temperaturze 100 stopni [MASK].", "celsjusza"),
    ("pl", "Mikołaj Kopernik był polskim [MASK].", "astronomem"),
    ("pl", "W lecie jest bardzo [MASK].", "gorąco"),
    ("pl", "Python to popularny język [MASK].", "programowania"),
    ("pl", "Pies jest najlepszym przyjacielem [MASK].", "człowieka"),
    ("pl", "Sztuczna inteligencja zmienia [MASK].", "świat"),
    ("en", "Paris is the capital of [MASK].", "france"),
    ("en", "The cat sat on the [MASK].", "mat"),
    ("en", "Water boils at 100 degrees [MASK].", "celsius"),
    ("en", "BERT is a language [MASK].", "model"),
    ("en", "She opened the door and [MASK] inside.", "walked"),
    ("en", "The sun rises in the [MASK].", "east"),
    ("en", "Machine learning is a branch of artificial [MASK].", "intelligence"),
]

# ---------- 3b. Klasyfikacja sentymentu: (lang, tekst, etykieta) ----------
CLS_EXAMPLES = [
    ("pl", "Produkt spełnił wszystkie moje oczekiwania.", "positive"),
    ("pl", "Obsługa była fatalna, nigdy więcej tu nie wrócę.", "negative"),
    ("pl", "Paczka dotarła we wtorek.", "neutral"),
    ("pl", "Świetna jakość, polecam każdemu!", "positive"),
    ("pl", "Telefon zepsuł się po tygodniu, rozczarowanie.", "negative"),
    ("pl", "Film trwa dwie godziny i jest nakręcony w Krakowie.", "neutral"),
    ("pl", "Jedzenie było pyszne, a kelnerka bardzo miła.", "positive"),
    ("pl", "Aplikacja ciągle się zawiesza i jest bezużyteczna.", "negative"),
    ("en", "This product exceeded all my expectations.", "positive"),
    ("en", "Terrible service, I will never come back.", "negative"),
    ("en", "The package arrived on Tuesday.", "neutral"),
    ("en", "The battery life is amazing and the screen is gorgeous.", "positive"),
    ("en", "It broke after one week, total waste of money.", "negative"),
    ("en", "The meeting is scheduled for 3 pm in room 12.", "neutral"),
    ("en", "I absolutely loved the new album.", "positive"),
]

# ---------- 3c. Kontynuacja tekstu: (lang, początek) ----------
CONTINUATION_PROMPTS = [
    ("pl", "Rozwój sztucznej inteligencji w ostatnich latach"),
    ("pl", "W dawnych czasach, w małej wsi pod Krakowem"),
    ("pl", "Najważniejszym wyzwaniem współczesnej medycyny jest"),
    ("pl", "Podczas wycieczki w Tatry zauważyliśmy"),
    ("pl", "Klimat na Ziemi zmienia się, ponieważ"),
    ("pl", "Programowanie w języku Python jest popularne, ponieważ"),
    ("pl", "Wczoraj wieczorem usłyszałem dziwny dźwięk, który"),
    ("pl", "Polska gospodarka w XXI wieku"),
    ("en", "The development of artificial intelligence in recent years"),
    ("en", "Once upon a time, in a small village near the mountains,"),
    ("en", "The most important challenge of modern medicine is"),
    ("en", "When I opened the old box in the attic, I found"),
    ("en", "Climate change is happening because"),
    ("en", "Python is a popular programming language because"),
    ("en", "Last night I heard a strange noise that"),
]

# ---------- 3d. Pytania otwarte (bez kontekstu): (lang, pytanie, słowa kluczowe) ----------
OPEN_QA = [
    ("pl", "Czym jest mechanizm self-attention?", ["attention", "uwag", "token"]),
    ("pl", "Kto napisał „Pana Tadeusza”?", ["mickiewicz"]),
    ("pl", "Jaka jest stolica Francji?", ["paryż"]),
    ("pl", "Ile wynosi pierwiastek kwadratowy z 144?", ["12"]),
    ("pl", "W którym roku rozpoczęła się II wojna światowa?", ["1939"]),
    ("pl", "Co to jest fotosynteza?", ["światł", "słońc", "chlorofil", "dwutlenek"]),
    ("pl", "Jak nazywa się najdłuższa rzeka w Polsce?", ["wisła"]),
    ("pl", "Wyjaśnij, czym jest sieć neuronowa.", ["neuron", "warstw", "uczeni"]),
    ("pl", "Kto odkrył polon i rad?", ["curie", "skłodowsk"]),
    ("en", "What is the difference between a list and a tuple in Python?", ["mutable", "immutable"]),
    ("en", "Who wrote Hamlet?", ["shakespeare"]),
    ("en", "What is the capital of Australia?", ["canberra"]),
    ("en", "Explain what a transformer model is in one paragraph.", ["attention"]),
    ("en", "What is the boiling point of water at sea level in Celsius?", ["100"]),
    ("en", "Who painted the Mona Lisa?", ["leonardo", "vinci"]),
]

# ---------- 3e. Tłumaczenie: pary (en, pl) ----------
TRANSLATION_PAIRS = [
    ("Artificial intelligence is changing the world.", "Sztuczna inteligencja zmienia świat."),
    ("I would like to book a table for two.", "Chciałbym zarezerwować stolik dla dwóch osób."),
    ("The train to Kraków leaves at eight o'clock.", "Pociąg do Krakowa odjeżdża o ósmej."),
    ("She has been learning Polish for three years.", "Uczy się polskiego od trzech lat."),
    ("The weather will be sunny tomorrow.", "Jutro będzie słonecznie."),
    ("Please send me the report by Friday.", "Proszę przesłać mi raport do piątku."),
    ("Neural networks learn from large amounts of data.", "Sieci neuronowe uczą się na dużych ilościach danych."),
    ("Where is the nearest pharmacy?", "Gdzie jest najbliższa apteka?"),
    ("The company announced record profits this quarter.", "Firma ogłosiła w tym kwartale rekordowe zyski."),
    ("Can you help me find my keys?", "Czy możesz mi pomóc znaleźć klucze?"),
    ("The new law will come into force next year.", "Nowa ustawa wejdzie w życie w przyszłym roku."),
    ("The students passed the exam despite the difficulties.", "Studenci zdali egzamin mimo trudności."),
    ("This book was written by a famous Polish author.", "Tę książkę napisał znany polski autor."),
    ("The doctor recommended a healthy diet and regular exercise.", "Lekarz zalecił zdrową dietę i regularne ćwiczenia."),
    ("We are planning a trip to the mountains in July.", "Planujemy wyjazd w góry w lipcu."),
]

# ---------- 3f. Streszczanie (EN – bart-large-cnn nie obsługuje polskiego) ----------
SUMMARY_TEXTS = [
    "Scientists at a European research institute have developed a battery that charges to 80 percent in under ten minutes. The prototype uses a silicon-based anode that tolerates rapid ion movement. Engineers say the technology could reach electric cars within five years, although mass production costs remain a major obstacle.",
    "The city council of Kraków approved a plan to add forty kilometres of new bicycle lanes by 2028. The investment will cost about 120 million zloty and is partly financed by European Union funds. Officials hope the project will reduce car traffic in the centre and improve air quality.",
    "A new study published in a leading medical journal found that adults who walk at least 7,000 steps a day have a significantly lower risk of heart disease. Researchers followed more than 20,000 participants for ten years. They stress that even modest increases in daily activity bring measurable health benefits.",
    "The central bank kept interest rates unchanged on Wednesday, citing persistent inflation and uncertain economic growth. Analysts had expected a small cut. The governor said future decisions would depend on incoming data, especially energy prices and wage growth over the coming months.",
    "Archaeologists working in southern Italy have uncovered a well-preserved Roman villa with colourful floor mosaics. The site, discovered during road construction, dates back to the second century. Experts believe the villa belonged to a wealthy merchant and plan to open part of it to visitors next summer.",
    "A major software company released a new version of its operating system that includes an AI assistant integrated into the search bar. The update also improves battery life on laptops. Critics have raised concerns about privacy, as the assistant processes some user data in the cloud.",
    "Heavy rainfall caused flooding in several towns in the south of the country over the weekend. Hundreds of residents were evacuated, and rescue teams used boats to reach isolated homes. Authorities warned that river levels could stay high for several days and urged people to avoid travelling.",
    "The national football team won 2-1 against its rival in a dramatic qualifying match. The winning goal was scored in the final minutes by a young striker making his debut. The victory puts the team at the top of the group with two games remaining.",
    "Astronomers announced the discovery of a rocky planet slightly larger than Earth orbiting a nearby star. The planet lies in the habitable zone, where liquid water could exist. Follow-up observations with a space telescope will try to detect whether the planet has an atmosphere.",
    "A university in Warsaw has launched a free online course on machine learning for beginners. More than 5,000 people registered during the first week. The course covers basic statistics, neural networks and ethical issues, and it is taught in both Polish and English.",
    "Farmers across the region report lower harvests this year after an unusually dry summer. Wheat yields fell by about fifteen percent, while fruit growers suffered from early frost in spring. The government is considering financial aid for the worst-affected farms.",
    "A popular streaming service announced it will raise subscription prices by two euros next month. The company said the increase will fund new original productions and improved video quality. Some customers have already said they plan to cancel their accounts in response.",
    "Doctors at a regional hospital performed the first robot-assisted heart surgery in the country. The patient, a 54-year-old man, left the hospital after four days. Surgeons said the technique allows smaller incisions, less pain and a considerably shorter recovery time.",
    "The airline cancelled more than two hundred flights on Monday because of a strike by ground staff. Passengers faced long queues and delays at several major airports. Union leaders said talks with management would continue, but they did not rule out further walkouts.",
    "Researchers have trained a language model that can translate between more than one hundred languages, including many with few written resources. The team says the system is especially useful for communities that are poorly served by existing tools. The model and its code were released as open source.",
]

# ---------- 4. QA z kontekstem: 30 pozycji (lang, kontekst, pytanie, [odpowiedzi referencyjne]) ----------
QA_DATASET = [
    # --- polski (15) ---
    ("pl", "Python jest językiem programowania wysokiego poziomu, stworzonym przez Guido van Rossuma. Jego pierwsza publiczna wersja została wydana w 1991 roku.",
     "Kto stworzył język Python?", ["Guido van Rossum", "Guido van Rossuma"]),
    ("pl", "Wisła jest najdłuższą rzeką Polski. Ma długość około 1047 kilometrów i uchodzi do Morza Bałtyckiego.",
     "Jak długa jest Wisła?", ["1047 kilometrów", "około 1047 kilometrów"]),
    ("pl", "Mikołaj Kopernik urodził się w 1473 roku w Toruniu. Jest autorem teorii heliocentrycznej.",
     "W którym mieście urodził się Mikołaj Kopernik?", ["w Toruniu", "Toruniu", "Toruń"]),
    ("pl", "Mikołaj Kopernik urodził się w 1473 roku w Toruniu. Jest autorem teorii heliocentrycznej.",
     "Kiedy urodził się Kopernik?", ["1473", "w 1473 roku", "1473 roku"]),
    ("pl", "Politechnika Krakowska została założona w 1945 roku. Jej siedziba znajduje się przy ulicy Warszawskiej w Krakowie.",
     "W którym roku założono Politechnikę Krakowską?", ["1945", "w 1945 roku", "1945 roku"]),
    ("pl", "Mechanizm self-attention pozwala modelowi ocenić, jak bardzo każdy token w sekwencji jest powiązany z pozostałymi tokenami. Został spopularyzowany przez architekturę Transformer, opisaną w 2017 roku.",
     "Jaka architektura spopularyzowała mechanizm self-attention?", ["Transformer", "architekturę Transformer", "przez architekturę Transformer"]),
    ("pl", "Fryderyk Chopin był polskim kompozytorem i pianistą epoki romantyzmu. Zmarł w Paryżu w 1849 roku.",
     "Gdzie zmarł Fryderyk Chopin?", ["w Paryżu", "Paryżu", "Paryż"]),
    ("pl", "Tatry są najwyższym pasmem górskim w Polsce. Najwyższym szczytem polskich Tatr są Rysy, mające 2499 metrów nad poziomem morza.",
     "Który szczyt jest najwyższy w polskich Tatrach?", ["Rysy"]),
    ("pl", "Procesor graficzny (GPU) został zaprojektowany do równoległego wykonywania wielu prostych obliczeń. Dzięki temu świetnie nadaje się do trenowania sieci neuronowych.",
     "Do czego świetnie nadaje się GPU?", ["do trenowania sieci neuronowych", "trenowania sieci neuronowych"]),
    ("pl", "Adam Mickiewicz napisał epopeję narodową „Pan Tadeusz”. Utwór został wydany w 1834 roku w Paryżu.",
     "Kto napisał „Pana Tadeusza”?", ["Adam Mickiewicz"]),
    ("pl", "Ziemia obiega Słońce w ciągu około 365 dni. Jeden obrót Ziemi wokół własnej osi trwa około 24 godzin.",
     "Ile trwa jeden obrót Ziemi wokół własnej osi?", ["24 godzin", "około 24 godzin"]),
    ("pl", "Bitwa pod Grunwaldem odbyła się 15 lipca 1410 roku. Wojska polsko-litewskie pokonały w niej zakon krzyżacki.",
     "Kogo pokonały wojska polsko-litewskie pod Grunwaldem?", ["zakon krzyżacki", "krzyżaków"]),
    ("pl", "Biblioteka PyTorch została opracowana przez zespół Facebook AI Research. Jest szeroko stosowana w badaniach nad uczeniem głębokim.",
     "Przez kogo została opracowana biblioteka PyTorch?", ["Facebook AI Research", "zespół Facebook AI Research", "przez zespół Facebook AI Research"]),
    ("pl", "Kraków był stolicą Polski do końca XVI wieku. Następnie stolicę przeniesiono do Warszawy.",
     "Do jakiego miasta przeniesiono stolicę Polski?", ["Warszawy", "do Warszawy", "Warszawa"]),
    ("pl", "Maria Skłodowska-Curie dwukrotnie otrzymała Nagrodę Nobla: z fizyki w 1903 roku oraz z chemii w 1911 roku.",
     "W którym roku Maria Skłodowska-Curie otrzymała Nagrodę Nobla z chemii?", ["1911", "w 1911 roku", "1911 roku"]),
    # --- angielski (15) ---
    ("en", "The Transformer architecture was introduced in the 2017 paper 'Attention Is All You Need' by researchers at Google.",
     "In which year was the Transformer architecture introduced?", ["2017", "in 2017"]),
    ("en", "The Transformer architecture was introduced in the 2017 paper 'Attention Is All You Need' by researchers at Google.",
     "Which company's researchers introduced the Transformer?", ["Google"]),
    ("en", "BERT is an encoder-only model pretrained with masked language modeling. It was released by Google in 2018.",
     "How is BERT pretrained?", ["masked language modeling", "with masked language modeling"]),
    ("en", "The Eiffel Tower is located in Paris and was completed in 1889. It is 330 metres tall.",
     "How tall is the Eiffel Tower?", ["330 metres", "330 metres tall"]),
    ("en", "Marie Curie was born in Warsaw in 1867. She moved to Paris to study at the Sorbonne.",
     "Where was Marie Curie born?", ["Warsaw", "in Warsaw"]),
    ("en", "Mount Everest is the highest mountain above sea level. It lies on the border between Nepal and China.",
     "Which mountain is the highest above sea level?", ["Mount Everest", "Everest"]),
    ("en", "GPT-2 is a decoder-only language model released by OpenAI in 2019. The largest version has 1.5 billion parameters.",
     "How many parameters does the largest GPT-2 have?", ["1.5 billion", "1.5 billion parameters"]),
    ("en", "The Amazon is the largest rainforest on Earth. Most of it is located in Brazil.",
     "In which country is most of the Amazon rainforest located?", ["Brazil", "in Brazil"]),
    ("en", "Water boils at 100 degrees Celsius at sea level. At higher altitudes the boiling point is lower.",
     "At what temperature does water boil at sea level?", ["100 degrees Celsius"]),
    ("en", "Linus Torvalds created the Linux kernel in 1991. He later also created the Git version control system.",
     "Who created the Linux kernel?", ["Linus Torvalds"]),
    ("en", "Linus Torvalds created the Linux kernel in 1991. He later also created the Git version control system.",
     "What version control system did Linus Torvalds create?", ["Git", "the Git version control system", "Git version control system"]),
    ("en", "The T5 model treats every NLP task as a text-to-text problem. It was developed by Google Research.",
     "How does T5 treat every NLP task?", ["as a text-to-text problem", "text-to-text problem"]),
    ("en", "Tokyo is the capital of Japan and one of the most populous cities in the world.",
     "What is the capital of Japan?", ["Tokyo"]),
    ("en", "The KV cache stores the key and value tensors of previous tokens. This avoids recomputing them at every generation step.",
     "What does the KV cache store?", ["the key and value tensors of previous tokens", "key and value tensors of previous tokens", "key and value tensors"]),
    ("en", "Hugging Face was founded in 2016. Its Transformers library provides thousands of pretrained models.",
     "In what year was Hugging Face founded?", ["2016", "in 2016"]),
]

# ---------- 5. Attention: pary zdań (słowo zależne od kontekstu) ----------
ATTENTION_PAIRS = [
    {"name": "zamek", "sentences": [
        {"text": "Zwiedziliśmy zabytkowy zamek.", "target": "zamek", "focus": ["Zwiedziliśmy", "zabytkowy"]},
        {"text": "Mechanik wymienił uszkodzony zamek.", "target": "zamek", "focus": ["Mechanik", "wymienił", "uszkodzony"]}]},
    {"name": "album_ksiazka", "sentences": [
        {"text": "Anna kupiła książkę i album. Otworzyła go.", "target": "go", "focus": ["książkę", "album"]},
        {"text": "Anna kupiła album i książkę. Otworzyła ją.", "target": "ją", "focus": ["książkę", "album"]}]},
    {"name": "mysz", "sentences": [
        {"text": "Mysz komputerowa przestała reagować na kliknięcia.", "target": "Mysz", "focus": ["komputerowa", "kliknięcia"]},
        {"text": "Mysz polna zjadła ziarno w stodole.", "target": "Mysz", "focus": ["polna", "ziarno", "stodole"]}]},
]

# ---------- 6. Generowanie: prompty (tekst, słowa kluczowe do oceny merytorycznej) ----------
GEN_PROMPTS = [
    ("Wyjaśnij w kilku zdaniach, czym jest mechanizm uwagi w modelach Transformer.", ["uwag", "token"]),
    ("Kto napisał „Pana Tadeusza” i w którym roku utwór został wydany?", ["mickiewicz", "1834"]),
    ("Napisz krótkie opowiadanie o smoku, który boi się ognia.", []),
    ("Explain the difference between supervised and unsupervised learning.", ["label"]),
    ("Continue the story: The door slowly opened and", []),
]

# ---------- 7. Benchmark: krótkie prompty (3 PL + 2 EN) ----------
BENCH_PROMPTS = [CONTINUATION_PROMPTS[i][1] for i in (0, 1, 2, 8, 9)]
