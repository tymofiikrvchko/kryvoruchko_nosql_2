# Семантичний пошук за науковими статтями

Репозиторій містить послідовний пайплайн для пошуку в анотаціях arXiv:
підготовку 10 000 статей, побудову SPECTER2-ембеддингів, завантаження до
Pinecone, пошук із метаданими, дві стратегії chunking та гібридне
ранжування BM25 + vector search через Reciprocal Rank Fusion (RRF).

Усі шість етапів виконано послідовно на реальних даних. Параметри трьох
Pinecone indices, кількість vectors, rankings і висновки нижче отримані з
фактичних запусків; повні console logs збережено у `results/`.

## Структура

```text
.
├── .env.example
├── .gitignore
├── requirements.txt
├── data/
│   └── arxiv_subset.parquet       # генерується, не комітиться
├── embeddings/
│   ├── embeddings.npy            # генерується, не комітиться
│   └── manifest.json             # генерується, не комітиться
├── results/
│   ├── 01_prepare_data.txt
│   ├── 02_embed.txt
│   ├── 03_load_to_pinecone.txt
│   ├── 04_search.txt
│   ├── 05_chunking.txt
│   ├── 06_hybrid_search.txt
│   ├── 06_hybrid_search_authors.txt
│   └── validation_summary.txt
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_embed.py
│   ├── 03_load_to_pinecone.py
│   ├── 04_search.py
│   ├── 05_chunking.py
│   ├── 06_hybrid_search.py
│   └── common.py
└── tests/
    └── test_core.py
```

## Встановлення і порядок запуску

Перевірене середовище: Python 3.11. Команди потрібно запускати з кореня
цього репозиторію саме в порядку 01 → 06.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

cp .env.example .env
chmod 600 .env
# Вставити свій PINECONE_API_KEY у локальний .env

kaggle datasets download -d Cornell-University/arxiv
unzip arxiv.zip

python scripts/01_prepare_data.py
python scripts/02_embed.py
python scripts/03_load_to_pinecone.py
python scripts/04_search.py
python scripts/05_chunking.py
python scripts/06_hybrid_search.py
```

На Mac із 8 GB RAM `02_embed.py` автоматично обирає MPS, якщо Apple Metal
доступний, використовує `batch_size=1`, обмежує PyTorch двома CPU-потоками
та записує `embeddings.partial.*` після кожного батча. Після звичайного
переривання достатньо повторити ту саму команду: обробка продовжиться з
останнього завершеного рядка. Прапорець `--restart` потрібен лише для
свідомого видалення незавершеного checkpoint.

# Частина 1. Підготовка даних і вибір інструментів

## 1.1. Підготовка arXiv

Початковий файл — JSONL snapshot arXiv. Для кожної валідної статті
зберігаються `id`, `title`, `abstract`, `authors`, рік першої версії та
перша категорія. Порожні заголовки й анотації відкидаються, пробільні
символи нормалізуються, а ID перевіряються на унікальність.
Список `authors_parsed` зберігається повністю; обрізання до 200 символів
застосовується лише до компактної копії metadata в Pinecone, а не до
локального parquet або BM25 corpus.

Замість перших 10 000 рядків застосовано однопрохідний reservoir sampling
із `seed=42`. Snapshot майже хронологічний, тому перші записи містили б
переважно старі роботи і зробили б обов'язковий фільтр «останні п'ять
років» непоказовим. Reservoir sampling використовує O(10 000) пам'яті,
охоплює весь файл і відтворює ту саму вибірку при повторному запуску.

Фактичний результат `01_prepare_data.py`:

```text
Стратегія вибірки: reservoir; seed=42
Прочитано рядків: 3,134,984
Валідних записів у джерелі: 3,134,984
Завантажено статей: 10,000

Топ категорій: cs.CV=499, hep-ph=495, cs.LG=470,
quant-ph=428, hep-th=391, astro-ph=293, cs.CL=290.
Діапазон років: 1991–2026.
Статей cs.LG за 2022–2026 роки: 326.
Збережено в data/arxiv_subset.parquet
```

Повний очищений вивід: [`results/01_prepare_data.txt`](results/01_prepare_data.txt).

## 1.2. Вибір векторної бази

**Pinecone, Qdrant і Chroma.** Pinecone — пропрієтарна повністю керована
платформа: інфраструктуру, serverless storage і масштабування підтримує
провайдер, а клієнт працює через API. Це зручно для production-сервісу,
коли важливі мінімальні операційні витрати, автоматичне масштабування та
керований SLA, але немає потреби або можливості самостійно розгортати
движок. Офіційна документація описує Pinecone як managed service на AWS,
GCP та Azure, а юридичні умови — як proprietary platform
([architecture](https://docs.pinecone.io/guides/get-started/database-architecture),
[terms](https://www.pinecone.io/terms/)).

Qdrant має Apache 2.0 ліцензію, написаний на Rust і доступний як open-source
сервер, Managed Cloud, Hybrid Cloud та Private Cloud. Я б обрав його, коли
потрібні self-hosting, контроль над мережею й даними, власне налаштування
HNSW/quantization або розгортання у Kubernetes. Ціна такої свободи —
самостійне планування ресурсів, реплік, sharding, backup і оновлень у
self-hosted режимі. Продуктивність тут можна глибоко налаштовувати, але її
не можна чесно порівнювати з Pinecone одним числом без однакового corpus,
recall і hardware ([Qdrant deployment overview](https://qdrant.tech/documentation/guides/),
[Apache 2.0 license](https://github.com/qdrant/qdrant/blob/master/LICENSE)).

Chroma також має Apache 2.0 ліцензію та працює локально, self-hosted або як
керований Chroma Cloud. Локальний API робить його найпростішим вибором для
ноутбука, навчального прототипу чи невеликого RAG-проєкту; Chroma Cloud
додає serverless масштабування. Для великого production-навантаження я б
спершу провів benchmark і перевірив вимоги до distributed deployment,
надійності та фільтрації, а не припускав, що embedded-конфігурація матиме
ті самі характеристики ([Chroma overview](https://docs.trychroma.com/docs/overview/introduction),
[Chroma Cloud](https://docs.trychroma.com/cloud)).

Отже, в цій роботі Pinecone обрано через готовий serverless сервіс і
відсутність необхідності адмініструвати кластер. Qdrant був би моїм вибором
для контрольованого self-hosted production, а Chroma — для максимально
швидкого локального прототипу.

## 1.3. Вибір моделі та метрики

**Чому SPECTER2, а не all-MiniLM-L6-v2.** `all-MiniLM-L6-v2` — компактна
універсальна sentence-transformer модель із 384-вимірним виходом, навчена
наближати семантично подібні речення й короткі абзаци. SPECTER2 має
768-вимірне представлення і спеціалізується саме на наукових документах:
базову модель навчали на понад шести мільйонах citation triplets, а родина
адаптерів охоплює classification, regression, proximity retrieval та
ad-hoc search. Для пошуку за title + abstract така предметна спеціалізація
важливіша за менший розмір універсальної моделі
([SPECTER2 base card](https://huggingface.co/allenai/specter2_base),
[MiniLM card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)).

Умова роботи прямо вимагає `allenai/specter2_base` через
`sentence-transformers`. Водночас актуальна model card пояснює, що це base
checkpoint, а для найкращої якості слід підключати task-specific adapter.
Щоб не покладатися на автоматичний mean pooling, `common.py` явно будує
`Transformer + CLS pooling`, відповідно до прикладу картки, та залишає
максимальну довжину 512 токенів. Це assignment-compatible base encoder;
retrieval adapter не використовується, бо його бібліотеки немає у заданому
`requirements.txt`.

**Що model card каже про метрику.** Актуальна картка SPECTER2 описує
навчання, task adapters, формат title + separator + abstract та CLS token,
але не встановлює одну обов'язкову similarity metric для цього base
checkpoint. Тому `cosine` — задокументоване інженерне рішення цієї роботи,
а не вигадана цитата з картки. Воно природне, бо всі vectors і queries
L2-нормалізуються. Метрику треба визначити під час створення Pinecone
index: вона задає score і порядок сусідів, тому невідповідність між
навчанням/нормалізацією моделі та index metric може змінити ranking.

## 1.4. Отримання ембеддингів

Кожний документ кодується як `title + " [SEP] " + abstract`. Скрипт
працює батчами, нормалізує вектори, перевіряє форму `(10000, 768)`, finite
values і норми. Manifest фіксує модель, pooling, dimension, SHA-256
впорядкованих arXiv ID і SHA-256 повного corpus (усі шість полів).
Тому як зміщення рядків, так і зміна тексту при незмінному ID виявляються
до завантаження. Ті самі hashes у metadata Pinecone перевіряються під час
пошуку, щоб не змішати remote vectors з іншою локальною вибіркою.

Фактичний запуск на Apple MPS завершився за 5 хв 21 с:

```text
Безпечний режим: device=mps:0, batch_size=1, cpu_threads=2.
Token audit (limit=512): over_limit=63, discarded_tokens=3771,
max_tokens=871, worst_arxiv_id=2608.11818
SPECTER2: 100% | 10000/10000 | 05:21 | 31.07 текст/s
Модель: allenai/specter2_base
Pooling: CLS; normalize_embeddings=True
Пристрій: mps:0
Оброблено текстів: 10,000
Форма ембеддингів: (10000, 768)
Розмірність: 768
Норма першого ембеддингу: 1.000000
Збережено в embeddings/embeddings.npy
```

Отже 63 із 10 000 документів перевищують model limit; сумарно encoder
відкинув 3 771 wordpiece tokens. Це виміряне обмеження paper-level
представлення, а не прихована втрата даних: повні abstracts залишаються в
parquet, а частина 4 окремо демонструє chunking для довгих текстів.

Незалежна перевірка всього масиву: `dtype=float32`, усі values finite,
мінімальна норма `0.99999982`, максимальна `1.00000012`, середня
`1.00000000`. SHA-256 `.npy`:
`daa47a649e107501968e6b0f192d8d18da82273e69f0df354620b6912aee147b`.
Очищений вивід: [`results/02_embed.txt`](results/02_embed.txt).

### Чому cosine similarity дорівнює dot product

Для ненульових векторів

\[
\cos(x,y)=\frac{x\cdot y}{\lVert x\rVert\lVert y\rVert}.
\]

Після L2-нормалізації `||x|| = ||y|| = 1`, тому знаменник дорівнює 1 і
`cos(x,y) = x·y`. Саме через це cosine і dot product повинні дати однакове
точне ранжування нормалізованих ембеддингів (окрім ties та похибок float).

# Частина 2. Pinecone та метадані

Скрипт створює `arxiv-papers` із `dimension=768` і `metric=cosine`, чекає
стану `ready`, перевіряє наявний index і завантажує записи батчами по 200 у
namespace `coursework-papers`. ID мають стабільний формат `paper_<row>`.

Метадані: `arxiv_id`, `title`, `abstract`, `authors`, `year`, `category`.
Abstract обрізається до 500 символів, authors — до 200: Pinecone обмежує
сумарні metadata одного record, а повний abstract уже зберігається в
parquet і дістається за `arxiv_id`. Поточний загальний metadata limit —
40 KB на record ([Pinecone limits](https://docs.pinecone.io/reference/api/database-limits)).

| Index | Dimension | Metric | Namespace | Фактична кількість |
|---|---:|---|---|---:|
| `arxiv-papers` | 768 | cosine | `coursework-papers` | 10 000 |
| `arxiv-chunks-fixed` | 768 | cosine | `coursework-chunks` | 90 |
| `arxiv-chunks-semantic` | 768 | cosine | `coursework-chunks` | 90 |

`03_load_to_pinecone.py` виконав 50 upsert-батчів по 200 records. Після
очікування eventual consistency Pinecone повернув:

```text
Векторів у namespace: 10,000
Загальна кількість векторів в індексі: 10,000
```

Повторний запуск безпечний: детерміновані IDs `paper_0...paper_9999`
оновлюються без попереднього видалення. Прапорець `--reset` потрібен лише
для свідомої повної заміни namespace.

Повний вивід: [`results/03_load_to_pinecone.txt`](results/03_load_to_pinecone.txt).

# Частина 3. Пошукові запити

## 3.1. Чистий семантичний пошук

Запит: `teaching machines to recognize objects in pictures`.

| Rank | Стаття | Категорія, рік | Score |
|---:|---|---|---:|
| 1 | Flexible Compositional Learning of Structured Visual Concepts | cs.CV, 2021 | 0.908140 |
| 2 | Allowing humans to interactively guide machines where to look... | cs.CV, 2024 | 0.901221 |
| 3 | Can VLMs Reason Robustly? A Neuro-Symbolic Investigation | cs.LG, 2026 | 0.899617 |
| 4 | Neural perceptual model to global-local vision... | cs.CV, 2013 | 0.898298 |
| 5 | Can machines think efficiently? | cs.LG, 2025 | 0.896771 |

Перші три результати безпосередньо стосуються compositional visual
concepts, human guidance для image classification і vision-language
reasoning. Це демонструє пошук за змістом без буквального повторення query.

## 3.2. Фільтрація

- A: `reinforcement learning agents learning from rewards`, `year >= 2022`
  (п'ять календарних років включно для запуску у 2026 році),
  `category = cs.LG`.
- B: `statistical methods for learning from data`, `year < 2015`, будь-яка
  категорія.

Фактичний top-5 для A:

| Rank | Стаття | Рік | Score |
|---:|---|---:|---:|
| 1 | Human-Inspired Framework to Accelerate Reinforcement Learning | 2023 | 0.953529 |
| 2 | Harnessing Discrete Representations For Continual Reinforcement Learning | 2023 | 0.947830 |
| 3 | Adaptive Policy Learning for Offline-to-Online Reinforcement Learning | 2023 | 0.942568 |
| 4 | Policy Regularization with Dataset Constraint for Offline Reinforcement Learning | 2023 | 0.941784 |
| 5 | Reinforcement Learning Agent Design and Optimization with Bandwidth Allocation Model | 2022 | 0.940283 |

Усі п'ять records справді мають `category=cs.LG` і `year>=2022`.

Фактичний top-5 для B:

| Rank | Стаття | Категорія, рік | Score |
|---:|---|---|---:|
| 1 | Understanding Random Forests: From Theory to Practice | stat.ML, 2014 | 0.930186 |
| 2 | On φ-families of probability distributions | math.PR, 2011 | 0.909366 |
| 3 | Partially linear models on Riemannian manifolds | math.ST, 2010 | 0.908127 |
| 4 | High-dimensional learning of linear causal networks... | stat.ML, 2013 | 0.906239 |
| 5 | Gaussian Processes and Limiting Linear Models | stat.ME, 2008 | 0.905562 |

Фільтр A одночасно звузив час і категорію та дав однорідну RL-видачу.
Фільтр B відкинув усі публікації 2015+ і залишив різні математичні та
статистичні категорії, тому тематичний склад виявився ширшим.

## 3.3. Cosine, dot product і L2

Усі три локальні метрики повернули ті самі п'ять документів у тому самому
порядку:

| Rank | Скорочена назва | Cosine | Dot | L2 distance |
|---:|---|---:|---:|---:|
| 1 | Flexible Compositional Learning... | 0.908140 | 0.908139 | 0.428627 |
| 2 | Allowing humans to interactively guide machines... | 0.901221 | 0.901221 | 0.444474 |
| 3 | Can VLMs Reason Robustly? | 0.899617 | 0.899617 | 0.448068 |
| 4 | Neural perceptual model to global-local vision... | 0.898298 | 0.898298 | 0.451003 |
| 5 | Can machines think efficiently? | 0.896771 | 0.896770 | 0.454378 |

Фактичні checks: `cosine top-5 == dot top-5: True`,
`cosine top-5 == L2 top-5: True`, `max|cosine-dot| = 0.00000018`.
У фінальному запуску Pinecone та exhaustive local search збіглися за всіма
п'ятьма документами й порядком. Для ANN це емпіричний результат конкретного
запуску, а не гарантія exact search на будь-якому corpus.

**Чи збігаються cosine і dot product?** Так, для одиничних document і query
vectors вони математично тотожні. Перевірка в скрипті друкує списки ID та
`max|cosine-dot|`.

**Чи відрізняється L2?** Для одиничних векторів точний порядок також має
збігтися:

\[
\lVert x-y\rVert^2=\lVert x\rVert^2+\lVert y\rVert^2-2x\cdot y
=2-2\cos(x,y).
\]

Максимізація cosine тому еквівалентна мінімізації L2. Можливі лише
відмінності через однакові score, float rounding або апроксимацію ANN, але
локальне exhaustive ranking має збігатися.

**Що було б без нормалізації?** Cosine усе ще вимірював би кут, але dot
product почав би залежати також від довжин векторів. L2 поєднував би
відмінність напрямку і модуля. Документ із великою нормою міг би піднятися
за dot product без кращої кутової близькості, тому три rankings уже не були
б гарантовано однаковими.

Повний вивід: [`results/04_search.txt`](results/04_search.txt).

# Частина 4. Chunking

Вибрано 30 статей із найбільшою кількістю слів в abstract. На фактичній
вибірці їх довжини становлять 301–365 слів. Налаштування fixed-size:
`chunk_size=150`, `overlap=30`, отже `stride=120`. Sentence-aware стратегія
спочатку евристично знаходить межі речень і пакує цілі речення до максимуму
150 слів; наддовге речення, якщо таке трапиться, додатково розділяється.

Локальна перевірка до кодування дала 90 fixed-size та 90 sentence-aware
chunks. Обидва Pinecone indices підтвердили по 90 vectors. Порівняння
перших результатів:

| Query | Fixed-size top-1 | Score | Sentence-aware top-1 | Score |
|---|---|---:|---|---:|
| neural network architectures for image recognition | AffWild Net and Aff-Wild Database, chunk 1 | 0.899744 | AffWild Net and Aff-Wild Database, chunk 1 | 0.896745 |
| quantum field theory and particle interactions | ROOT — A C++ Framework..., chunk 0 | 0.862582 | ROOT — A C++ Framework..., chunk 0 | 0.863871 |
| methods for optimizing reinforcement learning agents | AffWild Net and Aff-Wild Database, chunk 2 | 0.848759 | A Polynomial Algorithm for Some Relaxed Subset Sum Problems..., chunk 1 | 0.848766 |

Перший query дав тематично прийнятні image/emotion/CNN results. Для quantum
і reinforcement-learning queries candidate pool виявився слабшим: індекси
містять лише 30 найдовших abstracts, а не всі 10 000 papers. Це обмеження
експерименту важливіше за невелику різницю scores між стратегіями.

**Яка стратегія дає осмисленіші chunks?** Sentence-aware зазвичай краща
для читання й embedding, бо кінець chunk збігається з межею завершеної
думки. Fixed-size гарантує рівномірні розміри і простіший контроль вартості,
але не враховує синтаксис. У фактичній видачі fixed chunk для AffWild
починався контекстно залежним `So, they introduce...`, тоді як відповідний
sentence-aware chunk починався завершеною тезою `The purpose of this
project...`. Тому sentence-aware chunks були осмисленішими для читача,
хоча за top-1 score жодна стратегія не перемогла на всіх трьох queries.

**Чи є розрізані речення?** Fixed-size може завершитися посеред речення.
Тоді один vector втрачає продовження, а наступний починається без вступного
контексту; overlap 30 частково пом'якшує це, але не гарантує цілісності.
Фактичний fixed chunk 2 для *Stellar Motion Induced by Gravitational
Instabilities...* починається словом `initiate,` — це середина попереднього
речення. Sentence-aware версія натомість починає відповідний chunk з
`These motions appear...`.
Sentence-aware не ріже правильно розпізнані речення, проте regex є
евристикою. У фактичній статті `2402.15494` він помилково розділив
скорочення `Math. Program.`; подібний ризик є для формул і крапок у
посиланнях. Речення довше 150 слів усе одно розділяється, щоб не порушити
max size.

**Як overlap впливає на результат?** Для fixed-size кількість стартів
приблизно визначає `stride = chunk_size - overlap`. Більший overlap зменшує
stride, створює більше vectors і дублювання, збільшує час, storage та
вартість, але краще зберігає контекст на межах. Надто малий overlap дешевший,
проте релевантна фраза на межі може не потрапити цілком до жодного chunk.

Повні top-5 для обох стратегій і трьох queries:
[`results/05_chunking.txt`](results/05_chunking.txt).

# Частина 5. Гібридний пошук

BM25 будується локально з однаковим tokenizer для corpus і query. Default
строго відповідає умові та індексує `title + abstract`. Окремий запуск із
`--include-authors` додає metadata до lexical corpus як розширений
експеримент. Обидва варіанти фактично виконано: без authors стаття LeCun
була 4-ю за BM25, після додавання поля стала 1-ю. Це показує, що lexical
engine може шукати лише в тексті, який справді включено до corpus.

Vector search повертає 10 кандидатів Pinecone. RRF не змішує несумісні
raw BM25 і cosine scores, а використовує лише positions:

\[
RRF(d)=\sum_m\frac{1}{k+rank_m(d)}.
\]

Rank починається з 1, дублікати в одному списку враховуються один раз,
а ties вирішуються детерміновано.

## Обов'язкова порівняльна таблиця

| Запит | BM25 top-5 | Vector top-5 | Hybrid RRF top-5 | Висновок |
|---|---|---|---|---|
| `BERT fine-tuning` | 1. Question answering system...<br>2. Fine-Tuning Transformers... COVID-19<br>3. Z-BERT-A<br>4. BinaryBERT<br>5. Crowdsourcing... Healthcare | 1. Human-Inspired Framework to Accelerate RL<br>2. Stabilizing Policy Gradient Methods<br>3. Constraint-Anchored Attribution<br>4. Rethinking Self-Evolving Agents...<br>5. Exploiting Structure in Offline Multi-Agent RL | 1. Human-Inspired Framework...<br>2. Question answering system...<br>3. Fine-Tuning Transformers...<br>4. Stabilizing Policy Gradient...<br>5. Z-BERT-A | BM25 дав найбільш тематичний список за точними `BERT` і `fine-tuning`; dense base encoder помилково змістився до RL. |
| `Yann LeCun convolutional networks` | 1. Computational optimization of CNNs<br>2. Spatial Bias for Attention-free Networks<br>3. Dual Convexified CNNs<br>4. CNNs Applied to House Numbers... (LeCun)<br>5. Comb Convolution | 1. Competitive Learning... Fine-tuning of CNNs<br>2. Neural Architecture Search...<br>3. Review of Activation Functions<br>4. Deep Learning and AGI...<br>5. Weight Normalization | 1. Competitive Learning...<br>2. Computational optimization of CNNs<br>3. Neural Architecture Search...<br>4. Spatial Bias for Attention-free Networks<br>5. Review of Activation Functions | Strict BM25 знайшов потрібну статтю на rank 4 за словами з title; author-aware extension підняв її на rank 1. |
| `making computers understand human emotions from text` | 1. DepressionEmo<br>2. Deep learning for affective computing<br>3. Emoji-based Fine-grained Attention<br>4. Embedded Emotions<br>5. MolCA | 1. Deep learning for affective computing<br>2. Embedded Emotions<br>3. UniMEEC<br>4. Arthur: a new ECA...<br>5. DepressionEmo | 1. Deep learning for affective computing<br>2. DepressionEmo<br>3. Embedded Emotions<br>4. Continuous Emotion Recognition...<br>5. Emoji-based Fine-grained Attention | Vector search найкраще зрозумів перефразування; hybrid об'єднав точні й семантичні сигнали та підняв consensus candidate. |

У вибірці є стаття `1204.3968`, автор `LeCun Yann`, тому другий запит має
реального lexical кандидата.

**Який метод кращий?** Єдиного переможця немає. Для `BERT fine-tuning`
BM25 дав значно доречніші BERT papers, тоді як vector top-5 несподівано
складався переважно з reinforcement-learning робіт. Для `Yann LeCun...`
strict BM25 знайшов реальну статтю LeCun на rank 4 за термінами з title, а
author-aware extension підняв її на rank 1. Для природного перефразування
про розпізнавання емоцій vector search поставив *Deep learning for
affective computing: text-based emotion recognition...* на rank 1, а RRF
зробив його спільним переможцем. Отже, точні терміни/проіндексовані імена
виграють від BM25, перефразування — від dense search, а hybrid корисний як
стабільний компроміс.

**Чому в hybrid top-5 може бути документ, якого немає в окремих top-5?**
RRF об'єднує ширші top-10 candidate lists. Документ на позиціях 6–10 в
обох методах отримує два доданки й може випередити документ, який має лише
один високий rank. У strict default для emotion query фактичним
hybrid-only став `paper_3925` (*Continuous Emotion Recognition via Deep
Convolutional Autoencoder...*): його не було в жодному окремому top-5, але
він був у ширших candidate lists. В author-aware extension фінального
запуску hybrid-only також був `paper_3925`. Для перших двох queries
hybrid-only список був порожній.

**Як впливає `k=60` проти `k=1`?** При `k=1` різниця між першими positions
дуже велика, тому один rank №1 може домінувати. `k=60` згладжує сусідні
positions і сильніше винагороджує consensus двох списків. Для BERT та
LeCun queries top-5 ID не змінилися. У strict default для emotion query
`k=1` дав `[paper_3068, paper_6271, paper_4303, paper_5315, paper_6442]`,
а `k=60` — `[paper_3068, paper_6271, paper_4303, paper_3925,
paper_5315]`: згладжений варіант підняв consensus paper `paper_3925`.

Повні outputs:
[`strict title+abstract`](results/06_hybrid_search.txt) і
[`author-aware extension`](results/06_hybrid_search_authors.txt).

# Частина 6. Аналіз і висновки

## Семантичний пошук проти BM25

Загальне правило: BM25 варто надавати перевагу для точних назв методів,
артикулів, кодів, абревіатур, формул та авторів, якщо ці поля справді
включені до lexical corpus. Semantic search корисніший для природних
питань, синонімів і перефразувань, коли query та документ описують ту саму
ідею різними словами. Це підтвердили фактичні приклади: BM25 виграв для
`BERT fine-tuning` і частково `Yann LeCun convolutional networks`; vector search
найкраще відпрацював описове `making computers understand human emotions
from text`. Додавання `authors` принципово змінило LeCun BM25 rank з 4 на 1,
тому metadata сама по собі не допомагає BM25 — поле має бути токенізоване
та включене до lexical index.

## Вплив розміру chunk

Chunk на 10–15 слів часто не містить достатнього контексту для стабільного
семантичного представлення, різко збільшує кількість vectors і породжує
багато майже однакових hits. Chunk на 500+ слів може змішувати кілька тем;
для SPECTER2 частина входу після 512 wordpiece tokens буде обрізана, тому
інформація фізично не потрапить до embedding. Єдиного універсального
оптимуму немає: розмір залежить від структури документа, tokenizer,
довжини query, потрібної деталізації та вартості. Для коротких abstracts
150 слів з overlap 30 — обґрунтована стартова точка, яку слід оцінити на
реальних queries.

## Euclidean index для нормалізованих vectors

Для одиничних vectors `||x-y||² = 2 - 2cos(x,y)`, тому exact top-k для
мінімальної euclidean distance та максимальної cosine similarity буде
однаковим. Отже, створення euclidean index не зруйнувало б ranking лише
через нормалізацію; змінилися б scale та напрям score, а на практиці могли
б з'явитися невеликі відмінності через різні ANN index implementations.
Проблема стала б суттєвою для ненормалізованих vectors, де L2 враховує
довжину, а cosine — ні.

## Pinecone Starter і 10 мільйонів статей

Методичка згадує один index, але квоти сервісу змінюються. На момент
перевірки офіційна таблиця Starter вказує 5 serverless indexes на project,
2 GB storage на organization, 100 namespaces на index, 1 млн read units і
2 млн write units на місяць; Starter/Builder serverless працює в AWS
`us-east-1` ([актуальні limits](https://docs.pinecone.io/reference/api/database-limits)).
У фактичному Starter account успішно створено всі три потрібні indices;
кожен має `dimension=768`, `metric=cosine`, статус `ready`, а підтверджені
counts становлять 10 000, 90 і 90 vectors. Отже, застаріле твердження
методички про один index для цього account не спрацювало як обмеження.

Для 10 млн статей лише сирі float32 embeddings потребували б
`10,000,000 × 768 × 4 = 30.72 GB`, без metadata, ANN structures, replicas
та source text. Starter для цього непридатний. Потрібні паралельне й
checkpointed embedding на GPU workers, object storage з parquet як source
of truth, idempotent bulk import, production capacity/cost plan,
спостереження за throughput і, за потреби, quantization. Альтернатива —
self-hosted Qdrant із власним sharding/storage, якщо команда готова нести
операційне навантаження.

# Перевірка

Безпечні локальні перевірки:

```bash
python -m pip check
python -m py_compile scripts/*.py
python -m unittest discover -s tests -v
git check-ignore .env arxiv.zip arxiv-metadata-oai-snapshot.json \
  data/arxiv_subset.parquet embeddings/embeddings.npy
```

Поточний результат: 11 unit tests пройдено, Python compilation успішна,
`pip check` не знаходить конфліктів. Parquet має 10 000 унікальних ID,
шість потрібних columns і не містить null. `embeddings.npy` має перевірену
форму `(10000, 768)`, finite float32 values і одиничні норми. Три Pinecone
indices мають статус `ready` та точні counts 10 000/90/90; outputs усіх
скриптів збережено. Перед публікацією повторюється secret scan і перевірка
складу Git/ZIP.

# Джерела

- [arXiv Dataset — Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv)
- [SPECTER2 base model card](https://huggingface.co/allenai/specter2_base)
- [SPECTER2 repository](https://github.com/allenai/SPECTER2)
- [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Pinecone architecture](https://docs.pinecone.io/guides/get-started/database-architecture)
- [Pinecone limits](https://docs.pinecone.io/reference/api/database-limits)
- [Pinecone upsert limits](https://docs.pinecone.io/guides/index-data/upsert-data)
- [Qdrant deployment overview](https://qdrant.tech/documentation/guides/)
- [Qdrant Apache 2.0 license](https://github.com/qdrant/qdrant/blob/master/LICENSE)
- [Chroma overview](https://docs.trychroma.com/docs/overview/introduction)
- [Reciprocal Rank Fusion paper](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)
