# Семантичний пошук за науковими статтями

У цій роботі я зібрав невеликий пошуковик для наукових статей arXiv. Я
пройшов увесь шлях: від сирого JSONL і вибірки 10 000 статей до
ембеддингів, трьох індексів Pinecone, BM25 та гібридного пошуку через RRF.

Нижче я залишив не лише код, а й те, що побачив під час реальних запусків:
де семантичний пошук спрацював добре, де видав дивний результат, чим
відрізнялися стратегії chunking і які проблеми виникли на моєму Mac.
Повні логи лежать у `results/`, тому наведені цифри можна перевірити.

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

### Що сталося з моїм Mac на 8 GB

Це виявилася найпрактичніша частина роботи. Спочатку я запустив модель із
більшим `batch_size=16` і без жорсткого обмеження потоків. Mac почав сильно
гальмувати, а потім фактично завис і робоча сесія обірвалася. Точну
причину зависання я не перевіряв, але було схоже, що Mac одночасно вперся
в обмеження пам'яті й повністю завантажив процесор.

Цікавий момент: у Mac на Apple Silicon 8 GB - це unified memory, тобто не
окремі 8 GB для процесора і ще стільки ж для GPU. Цією самою пам'яттю
користуються macOS, Python, модель і MPS. Тому великий batch тут відчутно
болючіший, ніж може здатися лише за цифрою «8 GB».

Після падіння я змінив підхід:

- зменшив `batch_size` до 1;
- залишив PyTorch лише 2 CPU-потоки;
- увімкнув MPS, щоб використовувати Apple Metal;
- після кожного батча почав зберігати `embeddings.partial.*`;
- додав resume, щоб після переривання не починати 10 000 статей спочатку.

Спочатку я перевірив такий режим на кількох текстах, і лише потім запустив
весь датасет. У результаті повне кодування завершилося за 5 хв 21 с без
повторного падіння. Якщо процес перервати, достатньо ще раз виконати
`python scripts/02_embed.py`: скрипт продовжить із checkpoint. `--restart`
я залишив тільки для випадку, коли справді потрібно почати заново.

# Частина 1. Підготовка даних і вибір інструментів

## 1.1. Підготовка arXiv

Початковий файл - великий JSONL snapshot arXiv. Із кожної коректної статті
я залишив `id`, `title`, `abstract`, `authors`, рік першої версії та першу
категорію. Порожні заголовки й анотації відкинув, пробіли нормалізував, а
після збереження окремо перевірив унікальність ID.
Список `authors_parsed` зберігається повністю; обрізання до 200 символів
застосовується лише до компактної копії metadata в Pinecone, а не до
локального parquet або тексту для BM25.

Спочатку найпростішим варіантом здавалося взяти перші 10 000 рядків. Але
snapshot майже хронологічний, тому така вибірка складалася б переважно зі
старих робіт, а запит за останні п'ять років майже втрачав сенс. Через це я
використав однопрохідний reservoir sampling із `seed=42`. Він проходить
увесь файл, тримає в пам'яті лише 10 000 записів і дає ту саму вибірку при
повторному запуску.

Фактичний результат `01_prepare_data.py`:

```text
Стратегія вибірки: reservoir; seed=42
Прочитано рядків: 3,134,984
Валідних записів у джерелі: 3,134,984
Завантажено статей: 10,000

Топ категорій: cs.CV=499, hep-ph=495, cs.LG=470,
quant-ph=428, hep-th=391, astro-ph=293, cs.CL=290.
Діапазон років: 1991-2026.
Статей cs.LG за 2022-2026 роки: 326.
Збережено в data/arxiv_subset.parquet
```

Повний очищений вивід: [`results/01_prepare_data.txt`](results/01_prepare_data.txt).

## 1.2. Вибір векторної бази

Я порівнював Pinecone, Qdrant і Chroma. Pinecone - закрита керована
платформа: інфраструктурою, serverless storage і масштабуванням займається
провайдер, а я працюю через API. Для цього завдання це було зручно, бо мені
не довелося піднімати окремий сервер і налаштовувати кластер. У production
цей варіант також має сенс, коли команда хоче менше часу витрачати на
адміністрування
([architecture](https://docs.pinecone.io/guides/get-started/database-architecture),
[terms](https://www.pinecone.io/terms/)).

Qdrant має ліцензію Apache 2.0, написаний на Rust і може працювати на
власному сервері або у cloud. Я б дивився в його бік, якби потрібен був
повний контроль над даними, мережею, HNSW чи quantization. Мінус очевидний:
за ресурси, репліки, sharding, backup та оновлення тоді відповідає вже моя
команда. Порівнювати його швидкість із Pinecone «взагалі» я не став, бо без
однакових даних, hardware і recall це було б нечесно
([Qdrant deployment overview](https://qdrant.tech/documentation/guides/),
[Apache 2.0 license](https://github.com/qdrant/qdrant/blob/master/LICENSE)).

Chroma здалася мені найпростішою для локального прототипу або невеликого
RAG-проєкту: вона також має ліцензію Apache 2.0, швидко запускається
локально і має Chroma Cloud. Для великого навантаження я б спочатку зробив
окремий benchmark, бо локальна embedded-конфігурація і production
deployment - це не одне й те саме
([Chroma overview](https://docs.trychroma.com/docs/overview/introduction),
[Chroma Cloud](https://docs.trychroma.com/cloud)).

Мій вибір для цієї роботи - Pinecone, бо він дав готовий serverless index
без окремого адміністрування. Для self-hosted системи я б обрав Qdrant, а
для найшвидшого локального експерименту - Chroma.

## 1.3. Вибір моделі та метрики

**Чому я залишив SPECTER2, а не all-MiniLM-L6-v2.** MiniLM компактніша:
вона дає 384-вимірний вектор і добре підходить для звичайних речень та
коротких абзаців. SPECTER2 дає 768 вимірів, зате її навчали саме на
наукових документах і зв'язках цитування. Для моїх `title + abstract` ця
спеціалізація здалася важливішою за менший розмір MiniLM
([SPECTER2 base card](https://huggingface.co/allenai/specter2_base),
[MiniLM card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)).

Водночас тут є нюанс, який я помітив уже під час роботи. За умовою потрібна
саме `allenai/specter2_base` через `sentence-transformers`, але model card
називає її базовим checkpoint і радить task-specific adapters для кращої
якості. Щоб хоча б не отримати неявний mean pooling, у `common.py` я явно
зібрав `Transformer + CLS pooling` і залишив ліміт 512 токенів. Retrieval
adapter не додавав, бо його немає в заданому `requirements.txt`. Це також
пояснює, чому dense search інколи давав дивні результати.
У самій картці перелік задач сформульовано так: “Classification,
Regression, Proximity (Retrieval), Adhoc Search.”
([model card](https://huggingface.co/allenai/specter2_base)).

**Чому cosine.** У model card немає вимоги використовувати одну конкретну
метрику для base checkpoint. Я вибрав cosine і L2-нормалізував документи та
запити. Для мене це найзрозуміліший варіант: score показує близькість
напрямків векторів і не залежить від їх довжини. Метрику важливо вибрати до
створення Pinecone index, бо саме вона визначає порядок сусідів.

## 1.4. Отримання ембеддингів

Кожний документ я подавав у модель як `title + " [SEP] " + abstract`.
Після невдалого першого запуску мені було важливо не просто отримати файл,
а перевірити, що він не пошкодився: скрипт контролює форму `(10000, 768)`,
`NaN`/`infinity` та норми. У manifest я записав модель, pooling, dimension,
хеш порядку ID і хеш усього набору. Якщо випадково підкласти інший parquet
із тими самими ID, перевірка це теж побачить. Ці hashes я продублював у
Pinecone metadata, щоб не підписати старі віддалені вектори новими текстами.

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

Ще один результат, якого я спочатку не очікував: 63 із 10 000 документів
перевищили ліміт моделі. Загалом після 512-го wordpiece token було відкинуто
3 771 токен. Самі дані не зникли - повні abstracts залишилися в parquet,
але paper-level embedding уже не бачить їхній кінець. Саме тому chunking у
наступній частині має практичний сенс, а не є просто додатковою вправою.

Після завершення я окремо перевірив увесь масив: `dtype=float32`, усі
значення finite, мінімальна норма `0.99999982`, максимальна `1.00000012`,
середня `1.00000000`. SHA-256 `.npy`:
`daa47a649e107501968e6b0f192d8d18da82273e69f0df354620b6912aee147b`.
Очищений вивід: [`results/02_embed.txt`](results/02_embed.txt).

### Чому cosine similarity дорівнює dot product

Для ненульових векторів

\[
\cos(x,y)=\frac{x\cdot y}{\lVert x\rVert\lVert y\rVert}.
\]

Після L2-нормалізації `||x|| = ||y|| = 1`, тому знаменник дорівнює 1 і
`cos(x,y) = x·y`. Тобто однаковий порядок cosine і dot product у моєму
тесті - не випадковість, а наслідок нормалізації (за винятком ties і
похибок float).

# Частина 2. Pinecone та метадані

Далі я створив `arxiv-papers` із `dimension=768` і `metric=cosine`. Скрипт
чекає стану `ready`, перевіряє параметри вже наявного index і завантажує
записи по 200 у namespace `coursework-papers`. ID мають простий стабільний
формат `paper_<row>`.

У metadata я поклав `arxiv_id`, `title`, `abstract`, `authors`, `year` і
`category`. Abstract скоротив до 500 символів, authors - до 200. Повний
текст дублювати в Pinecone не бачив сенсу: він уже є в parquet і дістається
за `arxiv_id`, а metadata одного запису має загальний ліміт
40 KB ([Pinecone limits](https://docs.pinecone.io/reference/api/database-limits)).

| Index | Dimension | Metric | Namespace | Фактична кількість |
|---|---:|---|---|---:|
| `arxiv-papers` | 768 | cosine | `coursework-papers` | 10 000 |
| `arxiv-chunks-fixed` | 768 | cosine | `coursework-chunks` | 90 |
| `arxiv-chunks-semantic` | 768 | cosine | `coursework-chunks` | 90 |

У моєму запуску `03_load_to_pinecone.py` виконав 50 upsert-батчів по 200
записів. Після короткого очікування Pinecone повернув:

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

Мені сподобалося, що в перших результатах майже немає буквального
повторення запиту, але статті все одно пов'язані з розпізнаванням зображень,
vision-language моделями та взаємодією людини з класифікатором. Саме тут я
найкраще побачив різницю між пошуком за змістом і простим збігом слів.

## 3.2. Фільтрація

- A: `reinforcement learning agents learning from rewards`, `year >= 2022`
  (п'ять календарних років включно для запуску у 2026 році),
  `category = cs.LG`.
- B: `statistical methods for learning from data`, `year < 2015`, будь-яка
  категорія.

Мій top-5 для A:

| Rank | Стаття | Рік | Score |
|---:|---|---:|---:|
| 1 | Human-Inspired Framework to Accelerate Reinforcement Learning | 2023 | 0.953529 |
| 2 | Harnessing Discrete Representations For Continual Reinforcement Learning | 2023 | 0.947830 |
| 3 | Adaptive Policy Learning for Offline-to-Online Reinforcement Learning | 2023 | 0.942568 |
| 4 | Policy Regularization with Dataset Constraint for Offline Reinforcement Learning | 2023 | 0.941784 |
| 5 | Reinforcement Learning Agent Design and Optimization with Bandwidth Allocation Model | 2022 | 0.940283 |

Я окремо перевірив metadata: усі п'ять записів справді мають
`category=cs.LG` і `year>=2022`.

Мій top-5 для B:

| Rank | Стаття | Категорія, рік | Score |
|---:|---|---|---:|
| 1 | Understanding Random Forests: From Theory to Practice | stat.ML, 2014 | 0.930186 |
| 2 | On φ-families of probability distributions | math.PR, 2011 | 0.909366 |
| 3 | Partially linear models on Riemannian manifolds | math.ST, 2010 | 0.908127 |
| 4 | High-dimensional learning of linear causal networks... | stat.ML, 2013 | 0.906239 |
| 5 | Gaussian Processes and Limiting Linear Models | stat.ME, 2008 | 0.905562 |

Різниця вийшла помітною. Фільтр A одночасно обмежив рік і категорію, тому
видача вийшла майже повністю про RL. Фільтр B перевіряв лише рік, тож у
ньому залишилися різні математичні та статистичні категорії. Для себе я
зробив висновок, що metadata filters не замінюють семантичне ранжування, а
лише визначають, серед яких документів воно працює.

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

Мої перевірки дали `cosine top-5 == dot top-5: True`,
`cosine top-5 == L2 top-5: True`, `max|cosine-dot| = 0.00000018`.
У фінальному запуску Pinecone і повний локальний пошук збіглися за всіма
п'ятьма документами. Я не сприймаю це як гарантію для будь-якого набору:
Pinecone використовує ANN, а локально я порівнював усі 10 000 векторів.

**Чи збігаються cosine і dot product?** У моєму тесті - так. Після
нормалізації вектори документів і запиту мають одиничну норму, тому ці дві
метрики математично дають той самий порядок. Скрипт додатково друкує ID та
`max|cosine-dot|`.

**Чи відрізняється L2?** Для одиничних векторів точний порядок також має
збігтися:

\[
\lVert x-y\rVert^2=\lVert x\rVert^2+\lVert y\rVert^2-2x\cdot y
=2-2\cos(x,y).
\]

Отже, для одиничних векторів максимізація cosine еквівалентна мінімізації
L2. Незначні відмінності можуть з'явитися через однакові score, округлення
float або ANN, але точний локальний порядок має збігатися.

**Що було б без нормалізації?** Cosine і далі вимірював би кут, але dot
product уже залежав би ще й від довжини вектора. Документ із великою нормою
міг би піднятися вище без кращого змістового збігу. L2 також враховував би
і напрям, і довжину, тому однакового порядку трьох метрик я вже не очікував
би.

Повний вивід: [`results/04_search.txt`](results/04_search.txt).

# Частина 4. Chunking

Для експерименту я взяв 30 найдовших abstracts. У моїй вибірці це тексти
довжиною 301-365 слів. Налаштування fixed-size:
`chunk_size=150`, `overlap=30`, отже `stride=120`. Sentence-aware стратегія
спочатку шукає межі речень і пакує їх до максимуму 150 слів. Якщо одне
речення саме по собі довше, його все одно доводиться розділити.

До завантаження я отримав 90 fixed-size і 90 sentence-aware chunks. Після
upsert обидва Pinecone indices також показали по 90 векторів. Порівняння
перших результатів:

| Query | Fixed-size top-1 | Score | Sentence-aware top-1 | Score |
|---|---|---:|---|---:|
| neural network architectures for image recognition | AffWild Net and Aff-Wild Database, chunk 1 | 0.899744 | AffWild Net and Aff-Wild Database, chunk 1 | 0.896745 |
| quantum field theory and particle interactions | ROOT - A C++ Framework..., chunk 0 | 0.862582 | ROOT - A C++ Framework..., chunk 0 | 0.863871 |
| methods for optimizing reinforcement learning agents | AffWild Net and Aff-Wild Database, chunk 2 | 0.848759 | A Polynomial Algorithm for Some Relaxed Subset Sum Problems..., chunk 1 | 0.848766 |

Перший запит дав логічні image/emotion/CNN результати. А от відповіді для
quantum field theory та reinforcement learning спочатку здалися мені
дивними. Потім я побачив просту причину: chunk-індекси містять лише 30
найдовших abstracts, а не всі 10 000 статей. Тому слабка видача тут більше
говорить про маленький набір кандидатів, ніж про різницю між стратегіями.

**Яка стратегія дала осмисленіші chunks?** Мені більше сподобалася
sentence-aware: її частини легше читати, бо вони зазвичай збігаються з
межами думки. Fixed-size простіший і дає передбачуваний розмір, але не
бачить синтаксису. Наприклад, fixed chunk для AffWild починався з залежного
від попереднього контексту `So, they introduce...`, а sentence-aware - з
повної тези `The purpose of this project...`. Водночас за top-1 score
жодна стратегія не виграла всі три запити, тому я не роблю висновок лише
за одним числом.

**Чи були розрізані речення?** Так. Fixed-size chunk 2 для *Stellar Motion
Induced by Gravitational Instabilities...* починався словом `initiate,`,
тобто прямо із середини речення. Overlap 30 трохи повертає втрачений
контекст, але проблему повністю не прибирає. Sentence-aware версія в цьому
місці почалася нормально: `These motions appear...`.

При цьому sentence-aware теж не ідеальний. Regex помилково сприйняв крапку
в `Math. Program.` у статті `2402.15494` як кінець речення. Те саме може
статися у формулах чи посиланнях. Тобто назва стратегії не означає, що вона
справді «розуміє» речення - це лише краща евристика.

**Як overlap впливає на результат?** Тут компроміс доволі зрозумілий.
Більший overlap зменшує `stride`, створює більше векторів і повторів, тому
зростають час, storage та вартість. Зате фраза на межі частіше потрапляє
хоча б в один chunk повністю. Малий overlap дешевший, але контекст губиться
частіше. Для цього експерименту 30 слів здалися мені розумним стартом.

Повні top-5 для обох стратегій і трьох запитів:
[`results/05_chunking.txt`](results/05_chunking.txt).

# Частина 5. Гібридний пошук

BM25 я побудував локально й використав однакову токенізацію для документів
і запитів. Основний варіант за умовою індексує `title + abstract`. Потім я
окремо запустив `--include-authors`, щоб перевірити вплив авторів. Результат
був дуже наочний: стаття LeCun піднялася в BM25 з 4-го на 1-ше місце. Тобто
самої наявності поля в metadata недостатньо - BM25 шукає лише в тому тексті,
який я справді додав до його corpus.

Vector search також повертає 10 кандидатів. Я не складав напряму BM25 score
і cosine score, бо в них різний масштаб. RRF бере лише позиції документів:

\[
RRF(d)=\sum_m\frac{1}{k+rank_m(d)}.
\]

Rank починається з 1. Якщо один документ повториться у списку, я враховую
його лише один раз; однакові результати впорядковуються стабільно.

## Обов'язкова порівняльна таблиця

| Запит | BM25 top-5 | Vector top-5 | Hybrid RRF top-5 | Висновок |
|---|---|---|---|---|
| `BERT fine-tuning` | 1. Question answering system...<br>2. Fine-Tuning Transformers... COVID-19<br>3. Z-BERT-A<br>4. BinaryBERT<br>5. Crowdsourcing... Healthcare | 1. Human-Inspired Framework to Accelerate RL<br>2. Stabilizing Policy Gradient Methods<br>3. Constraint-Anchored Attribution<br>4. Rethinking Self-Evolving Agents...<br>5. Exploiting Structure in Offline Multi-Agent RL | 1. Human-Inspired Framework...<br>2. Question answering system...<br>3. Fine-Tuning Transformers...<br>4. Stabilizing Policy Gradient...<br>5. Z-BERT-A | BM25 дав найбільш тематичний список за точними `BERT` і `fine-tuning`; dense base encoder помилково змістився до RL. |
| `Yann LeCun convolutional networks` | 1. Computational optimization of CNNs<br>2. Spatial Bias for Attention-free Networks<br>3. Dual Convexified CNNs<br>4. CNNs Applied to House Numbers... (LeCun)<br>5. Comb Convolution | 1. Competitive Learning... Fine-tuning of CNNs<br>2. Neural Architecture Search...<br>3. Review of Activation Functions<br>4. Deep Learning and AGI...<br>5. Weight Normalization | 1. Competitive Learning...<br>2. Computational optimization of CNNs<br>3. Neural Architecture Search...<br>4. Spatial Bias for Attention-free Networks<br>5. Review of Activation Functions | Strict BM25 знайшов потрібну статтю на rank 4 за словами з title; author-aware extension підняв її на rank 1. |
| `making computers understand human emotions from text` | 1. DepressionEmo<br>2. Deep learning for affective computing<br>3. Emoji-based Fine-grained Attention<br>4. Embedded Emotions<br>5. MolCA | 1. Deep learning for affective computing<br>2. Embedded Emotions<br>3. UniMEEC<br>4. Arthur: a new ECA...<br>5. DepressionEmo | 1. Deep learning for affective computing<br>2. DepressionEmo<br>3. Embedded Emotions<br>4. Continuous Emotion Recognition...<br>5. Emoji-based Fine-grained Attention | Vector search найкраще зрозумів перефразування; hybrid об'єднав точні й семантичні сигнали та підняв спільного кандидата. |

У вибірці є стаття `1204.3968`, автор `LeCun Yann`, тому другий запит має
реального lexical кандидата.

**Який метод кращий?** Після трьох запитів я не можу назвати одного
переможця. BM25 найкраще спрацював для точного `BERT fine-tuning`. Для Yann
LeCun він знайшов потрібну статтю за словами в title, а після додавання
авторів підняв її з 4-го на 1-ше місце. Векторний пошук краще зрозумів
довге формулювання про емоції, але не був «магічно кращим»: для BERT базова
модель несподівано повернула кілька робіт про reinforcement learning.
Через це hybrid здався мені найпрактичнішим компромісом - він використовує
сильні сторони обох списків, хоча теж не гарантує ідеальної видачі.

**Чому в hybrid top-5 може з'явитися новий документ?** RRF працює не лише
з п'ятьма показаними рядками, а з двома списками top-10. Документ може бути,
наприклад, 6-м в обох списках: окремо його не видно, але він отримує два
внески й піднімається. Саме так для запиту про емоції в hybrid top-5
з'явився `paper_3925` (*Continuous Emotion Recognition via Deep
Convolutional Autoencoder...*). Для перших двох запитів такого документа
не було.

**Як впливає `k=60` проти `k=1`?** При `k=1` перші місця важать набагато
більше, тому один rank №1 може домінувати. `k=60` згладжує різницю й більше
винагороджує документи, які є в обох списках. Для BERT і LeCun top-5 ID не
змінилися. Для запиту про емоції
`k=1` дав `[paper_3068, paper_6271, paper_4303, paper_5315, paper_6442]`,
а `k=60` - `[paper_3068, paper_6271, paper_4303, paper_3925,
paper_5315]`: згладжений варіант підняв `paper_3925`, який підтримали обидва
методи.

Повні логи:
[`strict title+abstract`](results/06_hybrid_search.txt) і
[`author-aware extension`](results/06_hybrid_search_authors.txt).

# Частина 6. Аналіз і висновки

## Семантичний пошук проти BM25

Мій головний висновок: BM25 краще використовувати для точних назв методів,
кодів, абревіатур, формул та авторів. Семантичний пошук корисніший для
звичайних запитань, синонімів і перефразувань. У моїх прикладах BM25 виграв
для `BERT fine-tuning` і допоміг із `Yann LeCun convolutional networks`, а
vector search краще зрозумів описове `making computers understand human
emotions from text`. Але metadata сама по собі не допомагає BM25: поле
потрібно токенізувати й додати до lexical index.

## Вплив розміру chunk

З chunking теж немає одного правильного числа. Частини на 10-15 слів часто
втрачають контекст, створюють дуже багато векторів і майже однакових hits.
У 500+ словах, навпаки, можуть змішатися кілька тем, а все після 512
wordpiece tokens SPECTER2 просто не побачить. Для цих коротких abstracts
150 слів з overlap 30 виявилися нормальною стартовою точкою. Для іншого
типу документів я б обов'язково перевіряв параметри заново.

## Euclidean index для нормалізованих векторів

Для одиничних векторів `||x-y||² = 2 - 2cos(x,y)`, тому точний top-k за
мінімальною euclidean distance і максимальною cosine similarity однаковий.
Якби я створив euclidean index, змінилися б шкала та напрям score, але не
сам точний порядок. Невеликі відмінності все одно можливі через різні ANN
реалізації. Для ненормалізованих векторів ситуація вже інша: L2 враховує
довжину, а cosine - ні.

## Pinecone Starter і 10 мільйонів статей

У методичці було написано про один index, але в моєму акаунті це обмеження
вже не діяло. Я звірився з актуальною таблицею: Starter дозволяв 5
serverless indexes на project, 2 GB storage на organization, 100 namespaces
на index, 1 млн read units і 2 млн write units на місяць; serverless
Starter/Builder працював в AWS
`us-east-1` ([актуальні limits](https://docs.pinecone.io/reference/api/database-limits)).
Я справді створив усі три потрібні indices. Кожен має `dimension=768`,
`metric=cosine` і статус `ready`; кількості - 10 000, 90 та 90 векторів.

Для 10 млн статей лише сирі float32 embeddings зайняли б
`10,000,000 × 768 × 4 = 30.72 GB`, без metadata, ANN structures, replicas
та вихідного тексту. Тобто Starter тут точно не підходить. Я б розділив
кодування між GPU workers, зберігав parquet в object storage, робив
checkpoint та повторюваний bulk import, а ще заздалегідь рахував storage і
вартість. Інший варіант - self-hosted Qdrant, але тоді команда сама
відповідає за sharding, backup і стабільність.

# Що я перевірив перед здачею

Окремо прогнав такі локальні перевірки:

```bash
python -m pip check
python -m py_compile scripts/*.py
python -m unittest discover -s tests -v
git check-ignore .env arxiv.zip arxiv-metadata-oai-snapshot.json \
  data/arxiv_subset.parquet embeddings/embeddings.npy
```

У результаті всі 11 unit tests пройшли, Python-файли компілюються, а
`pip check` не знайшов конфліктів. У parquet рівно 10 000 унікальних ID і
немає null. `embeddings.npy` має форму `(10000, 768)`, тип `float32`, усі
значення finite і норми близькі до 1. Pinecone показав `ready` та кількості
10 000/90/90. Логи всіх шести скриптів я залишив у `results/`.

## Мій особистий підсумок

Після тестів я побачив, що vector search не завжди кращий за пошук за
словами. BM25 впевнено виграв на точному `BERT fine-tuning`, а базовий
SPECTER2 у тому самому запиті пішов у бік reinforcement learning. Зате для
нормального людського опису про розуміння емоцій семантичний пошук спрацював
краще. Тому після цього експерименту я б не викидав жоден із методів, а
поєднував їх через RRF і перевіряв якість на реальних запитах.

Ще один мій висновок взагалі не про формули: стабільність важливіша за
максимальний batch. Після падіння Mac я витратив час на MPS, маленький batch
і checkpoint, зате потім спокійно створив ембеддинги для всіх 10 000
статей і міг відновити процес після будь-якої зупинки. Для мене це була
найкорисніша практична частина завдання.

# Джерела

- [arXiv Dataset - Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv)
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
