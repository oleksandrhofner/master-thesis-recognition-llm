
## README

# 📘 Розпізнавання текстів, генерованих великими мовними моделями і написаних природною мовою

> Набір Python-скриптів для підготовки корпусу та статистичного порівняння природних текстів (NL) і текстів, згенерованих ChatGPT, DeepSeek і Gemini 3.5-flash-lite, за динамічними, мережевими, комбінаторними та частиномовними (PoS) характеристиками.

---

## 👤 Автор

- **ПІБ**: Гофнер Олександр
- **Група**: ФЕІм-23
- **Керівник**: Кушнір Олег, професор
- **Дата виконання**: 02.12.2026

---

## 📌 Загальна інформація

- **Тип проєкту**: дослідницький програмний комплекс (консольні скрипти для підготовки корпусу, обробки та статистичного аналізу даних)
- **Мова програмування**: Python 3.10+
- **Бібліотеки**:
  - підготовка корпусу: ebooklib, beautifulsoup4
  - PoS-кодування: spaCy (моделі `en_core_web_sm`, `uk_core_news_sm`), langdetect
  - аналіз і звіти: pandas, NumPy, SciPy, Matplotlib, seaborn, openpyxl
- **Зовнішні програми аналізу**: FA&R (флуктуаційний аналіз), linguistic-network (мовні мережі), Repetition (повторюваність)

---

## 🧠 Опис функціоналу

- 📚 **Підготовка природних текстів**: витягування глав з EPUB-книжок, очищення від службових розділів і розмітки, перевірка якості та нарізання книжки на фрагменти 55–80 КБ по межах абзаців і глав
- ✂️ **Підготовка згенерованих текстів**: видалення службових фраз чату («Sure, here is…», «To be continued» тощо) і обрізання задовгих текстів до 76 КБ по межі абзацу / речення
- 📏 **Вирівнювання вибірок за розміром**: відбір текстів 55–80 КБ і зрівняння середнього розміру природних і згенерованих текстів кожної теми (різниця ≤ 0.5 КБ)
- 🏷️ **PoS-представлення**: розмітка частин мови моделлю spaCy (теги Universal Dependencies) і заміна кожного слова числовим кодом частини мови 0–10; розділові знаки, пробіли й символи відкидаються
- 🗜️ **Коефіцієнт стиснення**: `zlib.compress(data, 9)` (DEFLATE = LZ77 + кодування Хаффмана), K = початковий розмір / розмір після стиснення
- 📥 **Автоматичне зчитування результатів** програм аналізу (Excel) з розпізнаванням розділу (1.4.1–1.4.5), варіанта графа (зважений / незважений) і режиму повторюваності (слова / символи, `+1 first`, `+1 each`, `+N each`)
- 📊 **Статистичне порівняння** NL з кожною моделлю окремо для 32 параметрів (16 для звичайного тексту + 16 для PoS-представлення):
  - Z-критерій: `Z = (mean_LLM − mean_NL) / ((SD_NL + SD_LLM) / 2)`, надійне розрізнення при |Z| > 3
  - t-критерій Велча, p-value, «ймовірність схожості» = p-value × 100 %
  - AUC (площа під ROC-кривою) і 95 % довірчий інтервал AUC за методом Newcombe (2006)
- 🖼️ **Графіки**: box-plot для кожного розділу, матриці AUC / Z «параметр × модель» для кожної теми та загальна по всіх темах
- 📑 **Excel-звіти**: значення параметрів кожного розділу і зведений файл по всіх 12 темах

---

## 🧱 Опис основних файлів

Скрипти наведено в порядку запуску:

| № | Файл | Призначення |
|---|------|-------------|
| 1 | `book_chapters.py` | EPUB-книжки → очищені фрагменти природних текстів 55–80 КБ + метадані корпусу (`corpus_metadata.csv`) |
| 2 | `trim_generated_text.py` | Очищення згенерованих текстів від службових фраз чату й обрізання до 76 КБ |
| 3 | `select_texts.py` | Відбір текстів 55–80 КБ і вирівнювання середнього розміру NL і LLM у кожній темі, звіт `selection_report.xlsx` |
| 4 | `main.py` (PoS-tagger) | Перетворення відібраних текстів на PoS-представлення: послідовність числових кодів частин мови |
| 5 | `lz_compression.py` | Стиснення текстів zlib (рівень 9) і таблиця `compression.xlsx` з коефіцієнтом стиснення |
| 6 | `text_compare.py` | Читання результатів усіх програм аналізу, статистичні тести, графіки та Excel-звіти |

Основні функції:

| Файл | Функція | Призначення |
|------|---------|-------------|
| `book_chapters.py` | `extract_chapters_from_epub()` | Витягує глави з EPUB, пропускає зміст, примітки, бібліографію тощо |
| | `validate_quality()` | Перевіряє частку літер (≥ 75 %), середню довжину слова (4–7) і відсутність розмітки PDF / LaTeX / HTML |
| | `chunk_book()` | Ділить книжку на збалансовані фрагменти 55–80 КБ, по можливості — по межах глав |
| `trim_generated_text.py` | `is_preamble()` | Розпізнає службові абзаци чату за шаблонами `PREAMBLE_PATTERNS` |
| | `trim_to_bytes()` | Обрізає текст до `MAX_BYTES` цілими абзацами, а потім цілими реченнями |
| `select_texts.py` | `select()` | Відбір за діапазоном розміру і вирівнювання середніх |
| | `cap_trim()` | Обрізає найбільші тексти до спільного рівня, щоб середні розміри груп збіглися |
| `main.py` (PoS-tagger) | `load_or_download_spacy_model()` | Завантажує модель spaCy (за відсутності — скачує), вимикає parser, ner і lemmatizer для швидкості |
| | `detect_language_fast()` | Визначає мову тексту (англійська / українська) за першими 1500 символами |
| | `process_text_folder()` | Розмічає частини мови й записує числові коди у `<файл>_output.txt`, веде статистику і лог невідомих тегів |
| `text_compare.py` | `load_all()` | Зчитує всі Excel-файли тем і груп, визначає розділ і варіант за назвою файлу |
| | `compute_stats()` | Z, t-критерій Велча, p-value, ймовірність схожості, AUC і його ДІ |
| | `auc_ci()` | 95 % довірчий інтервал AUC (Newcombe, 2006) |
| | `plot_section_boxes()` | Box-plot усіх параметрів розділу |
| | `plot_auc_text_vs_pos()` | Матриця AUC / Z «параметр × модель» |
| | `all_topics_excel()` | Зведений файл `all_topics_results.xlsx` по всіх темах |
| | `run()` / `run_from_ide()` | Запуск з терміналу / з PyCharm кнопкою ▶ Run |

---

## ▶️ Як запустити проєкт «з нуля»

### 1. Встановлення інструментів

- Python 3.10 або новіший (рекомендовано 3.12–3.13)
- PyCharm
- Програми FA&R, linguistic-network і Repetition (окремо для кроку 8)

### 2. Встановлення залежностей

```bash
pip install ebooklib beautifulsoup4 spacy langdetect pandas numpy scipy matplotlib seaborn openpyxl
python -m spacy download en_core_web_sm    # main.py скачає модель і сам, якщо її немає
# необов’язково (PCA і класифікатор):
pip install scikit-learn
```

### 3. Підготовка природних текстів — `book_chapters.py`

Вхід — EPUB-книжки, розкладені за темами:

```
books_chapters/
    Sport/        *.epub
    Psychology/   *.epub
    ...           (12 тем)
```

| Параметр | Значення | Що означає |
|----------|----------|------------|
| `INPUT_ROOT` | `"./books_chapters"` | папка з книжками |
| `TARGET_MIN_BYTES`, `TARGET_MAX_BYTES` | `55 * KB`, `80 * KB` | діапазон розміру фрагмента |
| `CHAPTER_BOUNDARY_SLACK` | `10 * KB` | наскільки раніше від ідеальної точки можна різати по межі глави |
| `MIN_CHAPTER_CHARS` | `3000` | коротші розділи вважаються сміттям (титульні сторінки тощо) |
| `SKIP_ALREADY_PROCESSED` | `False` | `True` — пропускати вже оброблені книжки (повторний запуск після збою) |

```bash
python book_chapters.py
```

Результат: `books_chapters2/Sport2/<книжка>_partNN_XXkb.txt`, `corpus_metadata.csv` у кожній темі та `corpus_metadata_all.csv` у корені. Вхідна папка не змінюється.

### 4. Підготовка згенерованих текстів — `trim_generated_text.py`

Вхід — тексти моделей, розкладені за моделями й темами:

```
generated_txt/
    Chatgpt/   gt_Sport/  gt_Psychology/ ...
    Deepseek/  gt_Sport/  ...
    Gemini/    gt_Sport/  ...
```

| Параметр | Значення | Що означає |
|----------|----------|------------|
| `INPUT_ROOT` | `"./generated_txt"` | папка зі згенерованими текстами |
| `MAX_BYTES` | `76 * KB` | довші тексти обрізаються до цього розміру |
| `MIN_BYTES` | `55 * KB` | коротші позначаються в лозі як «замалі» (не видаляються) |
| `REMOVE_CHAT_PREAMBLES` | `True` | видаляти службові абзаци чату |
| `NORMALIZE_PARAGRAPHS` | `True` | привести роздільник абзаців до `\n\n`, як у нарізаних книжках |
| `WRITE_CSV_LOG` | `False` | `True` — зберегти лог `trim_log.csv` |

```bash
python trim_generated_text.py
```

Результат: `generated_txt2/Chatgpt2/gt_Sport2/...` — суфікс `2` додається до кожної папки.

### 5. Відбір і вирівнювання розмірів — `select_texts.py`

Скрипт очікує папки з суфіксом `2`, отримані на кроках 4–5. Вкажи їх у налаштуваннях:

```python
GEN_DIR = "generated_txt2"     # усередині — Chatgpt2, Deepseek2, Gemini2
NT_DIR  = "books_chapters2"    # усередині — Sport2, Psychology2, ... (назва має закінчуватися на "2")
```

| Параметр | Значення | Що означає |
|----------|----------|------------|
| `SIZE_RANGE_KB` | `(55, 80)` | допустимий розмір тексту, КБ |
| `MATCH_MEAN_SIZE` | `True` | зрівнювати середній розмір NL і LLM |
| `TOLERANCE_KB` | `0.5` | допустима різниця середніх, КБ |
| `NL_SPLIT_MODE` | `"trim"` | кожен файл — один текст, задовгі обрізаються по межі абзацу (`"book"`, `"chapter"` — додаткова фрагментація) |
| `TRIM_GENERATED` | `True` | обрізати найбільші згенеровані тексти замість відкидання природних |
| `DRY_RUN` | `False` | `True` — лише показати результат без копіювання |

```bash
python select_texts.py
```

Результат: папки з суфіксом `3` (`generated_txt2/Chatgpt3/gt_Sport3/`, `books_chapters3/Sport3/`) і `selection_report.xlsx`. Оригінали в папках `...2` не змінюються.

### 6. PoS-представлення — `main.py` (PoS-tagger)

Скопіюй тексти з папок `...3` у папку `input/` поруч зі скриптом (підпапки зберігаються) і запусти:

```bash
python main.py
```

Кожне слово замінюється числовим кодом частини мови за тегами Universal Dependencies:

| Код | Теги UD | Частина мови |
|-----|---------|--------------|
| 0 | NOUN, PROPN | іменник, власна назва |
| 1 | VERB, AUX | дієслово, допоміжне дієслово |
| 2 | PRON | займенник |
| 3 | ADJ | прикметник |
| 4 | ADV | прислівник |
| 5 | ADP | прийменник |
| 6 | DET | детермінатив / артикль |
| 7 | CONJ, CCONJ, SCONJ | сполучник |
| 8 | NUM | числівник |
| 9 | PART | частка |
| 10 | INTJ | вигук |

PUNCT, SPACE, SYM і X (розділові знаки, пробіли, символи, нерозпізнані слова) відкидаються.

Результат:
- `output/<підпапка>/<файл>_output.txt` — коди через пробіл, напр. `6 0 1 5 6 3 0 ...`;
- `logs/pos_processing_stats.csv` — мова і кількість PoS-токенів для кожного файлу;
- `logs/unknown_tags.txt` — слова з тегами, яких немає в таблиці (якщо такі трапилися).

Мова визначається автоматично (langdetect): для англійських текстів — `en_core_web_sm`, для українських — `uk_core_news_sm`. У цьому корпусі всі тексти англомовні.

### 7. Обчислення параметрів

Тексти з папок `...3` (звичайні) і з папки `output/` (PoS) обробляються програмами аналізу (для кожної теми та групи окремо):

| Розділ | Програма | Налаштування |
|--------|----------|--------------|
| 1.4.1 | **FA&R** | Natural text; order of n-grams 1; split by word; boundary condition periodic; min tau 1; filter 3; windows overlapping, static; batch: Lmin → Fmin1 = 6, Lmax → Fmin2 = 8; batch window auto per file |
| 1.4.2 | **linguistic-network** | N-gram type words; n-gram size 1; bounds sentence (для PoS — Absent); use range 2; незважений і зважений граф |
| 1.4.3 | **Repetition** | analyse as set of characters і words; режими plus1 + first, plus1 + each, plusN + each; statistics start 85 %, step 1 |
| 1.4.4 | **`lz_compression.py`** | `zlib.compress(data, 9)` |

Для `lz_compression.py`: поклади `.txt` файли в папку `before_compression/` поруч зі скриптом і запусти:

```bash
python lz_compression.py
```

Результат — стиснені файли `*.zlib` і таблиця `after_compression/compression.xlsx` з колонками «Файл», «Початковий розмір, байт», «Розмір після стиснення, байт», «Коефіцієнт стиснення».

Для PoS-представлення (1.4.5) ті самі програми й `lz_compression.py` запускаються на файлах з `output/` (крок 7).

### 8. Структура результатів для `text_compare.py`

```
results/
    sport/                      <- тема
        human/                  <- природні тексти (або nt/, nl/)
            fluct.xlsx                                  <- 1.4.1 (у назві "fluct")
            network_unweighted.xlsx, network_weighted.xlsx   <- 1.4.2
            words_plus1_first_repetition.xlsx, char_plusN_each_repetition.xlsx, ...  <- 1.4.3 (6 файлів)
            compression.xlsx                            <- 1.4.4 (результат lz_compression.py)
            fluct_pos.xlsx, network_pos_..., ..._pos_repetition.xlsx, compression_pos.xlsx  <- 1.4.5
        chatgpt/  deepseek/  gemini/   <- те саме для кожної моделі
```

- Розділ визначається за ключовим словом у назві файлу: `fluct`, `network`, `repeat` / `repetition`, `compress`.
- Файли PoS-представлення мають містити окреме слово `pos` у назві.
- Для повторюваності в назві мають бути `words_` або `char_` і режим (`plus1_first`, `plus1_each`, `plusN_each`).
- Кожна таблиця: 1 рядок = 1 текст, є колонка з назвою файлу (`filename` / `file` / `name` / «Файл»).

### 9. Запуск аналізу результатів — `text_compare.py`

| Параметр | Значення за замовчуванням | Що означає |
|----------|---------------------------|------------|
| `RUN_RESULTS_DIR` | `"results"` | папка з результатами програм аналізу |
| `RUN_OUT_DIR` | `"report"` | куди зберегти звіт |
| `RUN_REF_GROUP` | `"human"` | папка з природними текстами |
| `RUN_TOPICS` | `None` | усі теми або список, напр. `["sport"]` |
| `RUN_SIZE_RANGE_KB` | `(55, 80)` | перевірка діапазону розмірів |
| `Z_THRESHOLD` | `3.0` | поріг надійного розрізнення |
| `RUN_AUC_MODE` | `"point"` | `"point"` — звичайний AUC, `"lower"` — нижня межа 95 % ДІ |
| `RUN_PLOTS` | `{"section_box", "auc_map"}` | які графіки будувати |
| `RUN_CLIP_OUTLIERS` | `True` | обрізати вісь Y на box-plot через викиди |
| `RUN_OPEN_REPORT` | `True` | відкрити папку звіту після завершення |

## 📤 Вихідні дані

```
report/
    reportSport/                          <- окрема папка на кожну тему
        1.4.1_dynamic/
            1.4.1_dynamic_box.png         <- box-plot параметрів розділу
            values_1.4.1_dynamic.xlsx     <- значення параметрів для кожного тексту
        1.4.2_network/  1.4.3_repeat/  1.4.4_compress/
        1.4.5_pos_dynamic/  1.4.5_pos_network/  1.4.5_pos_repeat/  1.4.5_pos_compress/
        auc_map_sport.png                 <- матриця AUC і Z теми
        texts_selected_sport.xlsx         <- які тексти увійшли в аналіз
    reportAllTopics/
        auc_map_all_topics.png            <- загальна матриця: AUC і кількість тем з |Z| > 3
        all_topics_results.xlsx           <- аркуші «Підсумок», «Середні по темах»,
                                             «Статистика по темах», «Усі тексти»
```

---

## 🖱️ Інструкція для користувача

1. Розкласти EPUB-книжки за темами в `books_chapters/` і запустити `book_chapters.py`.
2. Розкласти згенеровані тексти в `generated_txt/<Модель>/gt_<Тема>/` і запустити `trim_generated_text.py`.
3. Вказати в `select_texts.py` папки `...2` і запустити його. Перевірити в консолі та в `selection_report.xlsx`, що в кожній темі є тексти всіх груп, а середні розміри вирівняно.
4. Скопіювати тексти з папок `...3` в `input/` і запустити `main.py`, щоб отримати PoS-представлення в `output/`.
5. Обробити звичайні тексти (`...3`) і PoS-тексти (`output/`) програмами FA&R, linguistic-network, Repetition і скриптом `lz_compression.py`.
6. Розкласти Excel-результати за структурою `results/тема/група/`.
7. Запустити `text_compare.py`. У консолі буде видно кількість прочитаних текстів для кожного розділу і групи.
8. Переглянути `report/reportAllTopics/all_topics_results.xlsx` і матриці AUC. Параметр надійно розрізняє тексти, якщо |Z| > 3; AUC ≥ 0.9 означає добре розділення вибірок за рангами.

---

## 📷 Приклади / скриншоти

- Загальна матриця AUC і кількості тем з |Z| > 3 (`auc_map_all_topics.png`)
- Матриця AUC і Z однієї теми (`auc_map_<тема>.png`)
- Box-plot розділу (`1.4.x_..._box.png`)

(додайте зображення у папку `/screenshots/`)

---

## 🧪 Проблеми і рішення

| Проблема | Рішення |
|----------|---------|
| `ModuleNotFoundError: ebooklib` / `bs4` | `pip install ebooklib beautifulsoup4` |
| «Помилка відкриття EPUB» або «Немає якісних глав» | Пошкоджена або нестандартна книжка (скан, PDF всередині EPUB) — вона пропускається, решта обробляється |
| «Розмір книги не ділиться рівно на діапазон» | Хвіст книжки, який не вкладається в 55–80 КБ, відкидається; це нормально |
| У згенерованих текстах лишилися фрази чату | Додати шаблон у `PREAMBLE_PATTERNS` у `trim_generated_text.py` |
| `select_texts.py`: «Папку не знайдено» або «немає папок моделей, що закінчуються на 2» | Перевірити `GEN_DIR` / `NT_DIR`: це мають бути папки після кроків 4–5 (`generated_txt2`, `books_chapters2`) |
| `main.py`: «Модель 'en_core_web_sm' не знайдена» | Скрипт скачає модель автоматично (потрібен інтернет) або вручну: `python -m spacy download en_core_web_sm` |
| `main.py`: з’явився `logs/unknown_tags.txt` | Слова з тегом, якого немає в `POS_MAP`, пропущено; за потреби додати тег у `POS_MAP` |
| `main.py`: «Вхідну папку 'input' не знайдено» | Створити папку `input/` поруч зі скриптом і покласти туди `.txt` файли |
| Після відбору лишається мало природних текстів | Використати `NL_SPLIT_MODE = "trim"` або `"book"` і `TRIM_GENERATED = True` |
| Порожня колонка «Коефіцієнт стиснення» при читанні в pandas | `lz_compression.py` записує K формулою Excel без збережених значень; `text_compare.py` сам рахує K з колонок розмірів |
| `text_compare.py`: «Не знайдено жодних даних» | Перевірити структуру `results/тема/група/метод.xlsx` і `RUN_RESULTS_DIR` (за `RUN_ASK_FOLDER = True` відкриється вікно вибору папки) |
| Файли повторюваності для слів і символів перезаписують один одного | У назві файлу мають бути `words_` або `char_` і режим |
| p-value = 0 у таблицях | Значення менше за 10⁻³⁰⁰ (межа типу float); у звітах p-value зберігається в науковому форматі |
| Ящики на box-plot стиснуті в лінію | Окремі тексти з дуже великими значеннями (режими «each») — `RUN_CLIP_OUTLIERS = True` |

---

## 🧾 Використані джерела / література

- Документація pandas, NumPy, SciPy (`scipy.stats.ttest_ind`, `mannwhitneyu`), Matplotlib, seaborn, openpyxl
- Документація ebooklib і Beautiful Soup
- Документація spaCy (моделі `en_core_web_sm`, `uk_core_news_sm`) і langdetect
- Universal Dependencies: Universal POS tags. URL: https://universaldependencies.org/u/pos/
- Документація Python `zlib`; Deutsch P. DEFLATE Compressed Data Format Specification version 1.3 : RFC 1951. 1996.
- Ziv J., Lempel A. A universal algorithm for sequential data compression. *IEEE Transactions on Information Theory*. 1977.
- Welch B. L. The generalization of 'Student's' problem when several different population variances are involved. *Biometrika*. 1947.
- Hanley J. A., McNeil B. J. The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*. 1982.
- Newcombe R. G. Confidence intervals for an effect size measure based on the Mann–Whitney statistic. Part 2. *Statistics in Medicine*. 2006.
- Кушнір О., Васюта В., Горон Б. Комп’ютерна лінгвістика : навч. посіб. Львів : Сполом, 2026.

---

## Screenshots

