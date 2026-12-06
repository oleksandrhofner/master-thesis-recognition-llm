# -*- coding: utf-8 -*-
"""
text_compare.py — порівняння текстів, написаних людиною, і згенерованих LLM
за результатами різних методів аналізу (флуктуаційний, динамічний, мережевий,
повторюваність, стисливість, PoS тощо).

СТРУКТУРА ДАНИХ (папки):
    results/
        sport/                       <- тема
            human/                   <- природні тексти (або nt/, nl/)
                nt_fluct.xlsx        <- 1.4.1 (розпізнається за "fluct")
                network.xlsx         <- 1.4.2 (за "network"/"graph"/"net")
                repeat.xlsx          <- 1.4.3 (за "repeat"/"повтор")
                compress.xlsx        <- 1.4.4 (створює compress_texts.py)
                fluct_pos.xlsx       <- 1.4.5: те саме для PoS — у назві окреме слово "pos"
                network_pos.xlsx
                repeat_pos.xlsx
                compress_pos.xlsx
            chatgpt/  gemini/  deepseek/   <- те саме для кожної моделі

Кожна таблиця: 1 рядок = 1 текст, є колонка з назвою файлу (filename/file/name).
Які саме параметри аналізувати — задається в SECTIONS нижче.

ЗАПУСК З PYCHARM: відредагуйте блок RUN_* нижче і натисніть ▶ Run.

ЗАПУСК З ТЕРМІНАЛУ:
    python text_compare.py results --out report
    python text_compare.py results --out report --topics sport --methods fluct
    python text_compare.py results --out report --features gamma_avg r_avg
    python text_compare.py results --out report_len --length-range 8000 14000
    python text_compare.py --demo my_human_file.xlsx      # створити тестові дані

ЩО ВИДАЄ (у папці report/<тема>/):
    summary_sections.png            — ГОЛОВНИЙ підсумок: розділи 1.4.1–1.4.5 × моделі
                                      (ROC AUC, частка значущих параметрів, max |d|)
    stats_<тема>.xlsx               — усі тести (t-Велча, Манн–Вітні, FDR, Cohen's d), підсумок
    length_check.png                — довжина/словник текстів у групах (однорідність вибірок)
    1.4.x_<розділ>/                 — окрема папка на кожен розділ:
        kde/pairs/*.png             — графіки "NL vs модель": KDE + rug + t-тест
        kde/*__panels.png           — усі пари поруч;  kde/*__all.png — усі групи разом
        box.png, density.png        — box-плоти і розподіли параметрів
        vs_length.png               — залежність параметрів від довжини тексту
        effect_sizes.png            — розмір ефекту параметрів розділу
    effect_sizes_all.png, pca.png, correlation.png, classification.png, feature_importance.png
report/summary.xlsx, summary_*.png  — зведення по всіх темах
"""

import argparse
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ===================== ЗАПУСК З PYCHARM (кнопка ▶ Run) =========================
# Відредагуйте ці рядки і натисніть Run — термінал не потрібен.
# Шлях можна писати відносно папки зі скриптом або повний, напр. r"D:\Диплом\results"
RUN_RESULTS_DIR = "results"       # папка з даними: тема/група/метод.xlsx
RUN_OUT_DIR = "report"            # куди зберегти графіки і таблиці (див. RUN_REPORT_PER_TOPIC)
# True  — окрема папка для кожної теми всередині report/: report/reportSport, report/reportPolitics, ...,
#         а зведення по всіх темах — у report/reportAllTopics
# False — усе в одній папці report/ з підпапками тем
RUN_REPORT_PER_TOPIC = True
RUN_REF_GROUP = "human"           # назва папки з природними текстами
RUN_TOPICS = None                 # None = усі теми, або напр. ["sport", "politics"]
RUN_METHODS = None                # None = усі, або напр. ["dynamic", "dynamic_pos", "network"]
RUN_FEATURES = None               # None = усі ознаки, або напр. ["gamma_avg", "r_avg"]
RUN_LENGTH_RANGE = None           # None = без фільтра, або напр. (8000, 14000) — у словах
# ВИРІВНЮВАННЯ ЗА РОЗМІРОМ ФАЙЛІВ (вимога викладача):
#  1) у порівняння беруться лише тексти розміром у цих межах, КБ (None — без фільтра)
RUN_SIZE_RANGE_KB = (55, 80)
#  2) з природних текстів відкидаються крайні (найбільші або найменші), доки їх середній
#     розмір не зрівняється із середнім розміром згенерованих текстів (з точністю RUN_SIZE_TOLERANCE_KB)
RUN_MATCH_MEAN_SIZE = True
RUN_SIZE_TOLERANCE_KB = 0.5
# Критерій надійного розрізнення: Z = (mean_LLM - mean_NL) / ((SD_NL + SD_LLM) / 2)
# |Z| > Z_THRESHOLD — надійне розрізнення, |Z| <= Z_THRESHOLD — немає надійного розрізнення
Z_THRESHOLD = 3.0
# Який AUC показувати на графіках і в матрицях:
#   "lower" — нижня межа 95% довірчого інтервалу AUC (метод Newcombe, 2006): строгіша оцінка,
#             яка не дорівнює 1.00 навіть при повному розділенні вибірок (враховує розмір вибірки);
#   "point" — звичайний (точковий) AUC з вибірки
RUN_AUC_MODE = "point"
# Обрізати вісь Y на box-plot, якщо кілька текстів мають дуже великі значення
# (інакше всі ящики стискаються в лінію). Підпис про кількість обрізаних текстів не виводиться.
RUN_CLIP_OUTLIERS = True
RUN_CLASSIFICATION = False        # True — додатково класифікатор (довго; на графіки не впливає)
# Додаткові графіки (за потреби допишіть у RUN_PLOTS): "kde" ("NL vs модель" з t-тестом),
# Можна додати будь-що з: "box", "density", "vs_length", "effect_sizes", "overview",
# "means_ci", "planes", "pca", "correlation", "classification", "importance", "summary"
# ГОЛОВНІ ГРАФІКИ (рекомендовано для диплома):
#   "section_box" — один рисунок на розділ: box-plot усіх параметрів розділу (усі групи разом)
#   "auc_map"     — карта "параметр × модель": наскільки добре кожен параметр розрізняє тексти
RUN_PLOTS = {"section_box", "auc_map"}
# Які варіанти KDE-графіків зберігати:
#   "pairs"  — окремий файл на кожну пару NL vs модель (kde/pairs/)
#   "panels" — усі пари поруч на одному рисунку
#   "all"    — усі групи на одному графіку
RUN_KDE_VARIANTS = {"pairs", "panels", "all"}
# Додаткові види порівняльних графіків (у стилі "NL vs модель" з t-тестом), кожен у своїй папці:
#   "means"   — середнє ± 95% довірчий інтервал (найпростіше читати)
#   "boxplot" — ящик з вусами + точки-тексти
#   "violin"  — "скрипка": форма розподілу + медіана
#   "hist"    — гістограми (частка текстів у кожному інтервалі значень)
#   "ecdf"    — накопичена частка текстів (видно зсув усього розподілу)
# Напр.: RUN_PLOTS = {"kde", "means", "boxplot"}
# Повні Excel-таблиці зі статистикою (t, p, d, FDR, класифікація). False — лише значення параметрів.
RUN_FULL_EXCEL = False
RUN_ASK_FOLDER = True             # якщо папку не знайдено — відкрити вікно вибору папки
RUN_OPEN_REPORT = True            # відкрити папку зі звітом після завершення
# ==============================================================================

# ============================ НАЛАШТУВАННЯ ====================================
# Колонки, які не є ознаками тексту (службові) — будуть пропущені.
EXCLUDE_COLUMNS = {"no", "index", "id", "time", "f_min", "unnamed: 0", "spent time",
                   "time, second(s)", "avg token len"}
# Можливі назви колонки з ім'ям файлу (шукаються без урахування регістру).
ID_COLUMNS = ["filename", "file name", "file", "file_name", "name", "text", "document",
              "файл", "назва файлу", "ім'я файлу", "текст"]
# Можливі назви колонки з довжиною тексту (для графіків "ознака vs довжина").
LENGTH_COLUMNS = ["length", "n_words", "words", "tokens", "n_tokens", "l, word(s)"]
# Рядки-підсумки, які деякі програми дописують у кінець таблиці (не є текстами).
SUMMARY_ROWS = {"mean", "stddev", "std", "avg", "average", "median", "min", "max", "total", "sum",
                "root mean square", "rms", "deviation", "nan", ""}
# Як підписувати групи на графіках (ключ = назва папки в нижньому регістрі).
DISPLAY_NAMES = {"human": "NL", "nt": "NL", "nl": "NL", "natural": "NL", "people": "NL", "chatgpt": "ChatGPT2", "gemini": "Gemini2",
                 "deepseek": "DeepSeek2", "claude": "Claude", "llm": "LLM"}
# Ознаки, які НЕ використовуються в PCA і класифікації: вони описують розмір тексту,
# а не стиль, і "підказують" класифікатору відповідь, якщо довжини груп різні.
MULTIVAR_EXCLUDE = {"length", "vocabulary", "n_words", "words", "tokens", "n_tokens"}
# ======================= ПАРАМЕТРИ ДОСЛІДЖЕННЯ (розділ 1.4) =====================
# keys     — за якими словами в назві файлу розпізнати програму (без урахування регістру)
# features — які колонки аналізувати (назви як у таблиці, регістр не важливий).
#            None = усі числові колонки файлу (поки не відомо точні назви параметрів).
SECTIONS = [
    dict(key="dynamic", num="1.4.1", title="Динамічні властивості",
         keys=["fluct", "dynam", "batch_results", "динам", "флукт"],
         features=["r_avg", "rw_avg", "gamma_avg", "gammaw_avg"],
         # як підписувати параметри на графіках і в таблицях
         labels={"r_avg": "R_avg", "rw_avg": "R_avg_w",
                 "gamma_avg": "γ_avg", "gammaw_avg": "γ_avg_w"},
         # підгрупи: (назва, параметр для всіх слів, параметр для ключових слів)
         subgroups=[("Кластеризація", "r_avg", "rw_avg"),
                    ("Флуктуаційний аналіз (довгосяжні кореляції)", "gamma_avg", "gammaw_avg")]),
    dict(key="network", num="1.4.2", title="Мережеві властивості",
         keys=["network", "graph", "net", "мереж", "linguist"],
         # Два файли однієї програми: незважений і зважений граф. Слово в назві файлу визначає
         # варіант, а його позначка дописується до назв колонок: "Avg. Path Length [w]".
         # Порядок важливий: "unweight" перевіряється раніше, ніж "weight".
         variants=[("unweight", "unw"), ("weight", "w")],
         # колонки, які в обох файлах однакові (від ваг не залежать) — беруться один раз, без позначки
         shared=["clustering coefficient", "avg. neighbor count", "total elements"],
         features=["clustering coefficient", "avg. neighbor count",
                   "avg. path length [unw]", "avg. path length [w]", "avg. multiplicity [w]"],
         labels={"clustering coefficient": "C", "avg. neighbor count": "<k>",
                 "avg. path length [unw]": "L", "avg. path length [w]": "L_w",
                 "avg. multiplicity [w]": "<m>_w"},
         # що вимірює параметр (аналог "Кластеризація" / "Флуктуаційний аналіз" у 1.4.1)
         props={"clustering coefficient": "Коефіцієнт кластеризації",
                "avg. neighbor count": "Середня кількість сусідів (ступінь вузла)",
                "avg. path length [unw]": "Середня довжина шляху",
                "avg. path length [w]": "Середня довжина шляху",
                "avg. multiplicity [w]": "Середня кратність зв'язків"},
         # для якого графа (аналог "усі слова" / "ключові слова" у 1.4.1)
         kinds={"avg. path length [unw]": "Незважений граф", "avg. path length [w]": "Зважений граф",
                "avg. multiplicity [w]": "Зважений граф",
                "clustering coefficient": "Обидва графи", "avg. neighbor count": "Обидва графи"},
         kind_header="Граф"),
    dict(key="repeat", num="1.4.3", title="Повторюваність",
         keys=["repeat", "repetition", "recur", "повтор"],
         # 3 режими × (слова, символи) = 6 файлів; режим і одиниця визначаються за назвою файлу:
         #   ..._words_plus1_first_repetition.xlsx, ..._char_plusN_each_repetition.xlsx тощо.
         # Специфічні назви (char_/words_) перевіряються першими; файли без char/words
         # (старий формат) вважаються словами.
         variants=[("char_plus1_first", "c +1 first"), ("char_plus1_each", "c +1 each"),
                   ("char_plusn_each", "c +n each"),
                   ("words_plus1_first", "w +1 first"), ("words_plus1_each", "w +1 each"),
                   ("words_plusn_each", "w +n each"),
                   ("plus1_first", "w +1 first"), ("plus1_each", "w +1 each"), ("plusn_each", "w +n each")],
         # лише середні (Average); SD не використовується
         features=["average [w +1 first]", "average [w +1 each]", "average [w +n each]",
                   "average [c +1 first]", "average [c +1 each]", "average [c +n each]"],
         labels={"average [w +1 first]": "Avg words (+1, first)",
                 "average [w +1 each]": "Avg words (+1, each)",
                 "average [w +n each]": "Avg words (+N, each)",
                 "average [c +1 first]": "Avg chars (+1, first)",
                 "average [c +1 each]": "Avg chars (+1, each)",
                 "average [c +n each]": "Avg chars (+N, each)"},
         kinds={**{f"average [w {m}]": "Слова" for m in ("+1 first", "+1 each", "+n each")},
                **{f"average [c {m}]": "Символи" for m in ("+1 first", "+1 each", "+n each")}},
         kind_header="Одиниця", kind_in_title=False),   # слова/символи вже є в позначенні
    dict(key="compress", num="1.4.4", title="Стисливість",
         keys=["compress", "стисл", "стисн"],
         features=["коефіцієнт стиснення"],
         labels={"коефіцієнт стиснення": "K"},
         props={"коефіцієнт стиснення": "Коефіцієнт стиснення (початковий / стиснений розмір)"},
         # якщо колонка порожня (у Excel там формула, а значення не збережені) — рахуємо самі
         computed={"коефіцієнт стиснення": ("початковий розмір, байт", "розмір після стиснення, байт")}),
]
# Файл з PoS-представлення: у назві є окреме слово "pos" (напр. fluct_pos.xlsx, nt_pos_fluct.xlsx)
POS_TOKENS = {"pos", "пос"}
POS_NUM, POS_TITLE = "1.4.5", "PoS-представлення"
# Службові колонки: не є параметрами, але потрібні для перевірки впливу довжини тексту
AUX_COLUMNS = {"length", "vocabulary", "n_words", "words", "tokens", "n_tokens", "chars", "total elements",
               "l, word(s)", "l, character(s)", "filesize", "початковий розмір, байт",
               "розмір після стиснення, байт"}
# ==============================================================================

# Колонки з розміром файлу в байтах (беруться з результатів стисливості або повторюваності)
SIZE_COLUMNS = ["початковий розмір, байт", "filesize"]
KB = 1024
# Скільки ознак на одному рисунку-сітці.
FEATURES_PER_FIGURE = 12
# Рівень значущості.
ALPHA = 0.05
# Кольори груп (людина завжди синя, решта — з палітри).
REF_COLOR = "#1f77b4"
OTHER_COLORS = ["#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2"]
DPI = 150
# ==============================================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",       # підтримує кирилицю
    "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": DPI,
})


# ------------------------------ ЗАВАНТАЖЕННЯ -----------------------------------
def plot_kind(kind):
    """Будує графік лише якщо його вид є в RUN_PLOTS."""
    def deco(fn):
        def wrapper(*args, **kwargs):
            if kind in RUN_PLOTS:
                return fn(*args, **kwargs)
        wrapper.__name__ = fn.__name__
        return wrapper
    return deco


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        # беремо перший аркуш, на якому є колонка з назвою файлу і дані
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sheets = pd.read_excel(path, sheet_name=None)
        for name, sh in sheets.items():
            sh.columns = [str(c).strip() for c in sh.columns]
            if len(sh) and find_column(sh, ID_COLUMNS) is not None:
                if name != list(sheets)[0]:
                    print(f"  - {path.name}: дані взято з аркуша '{name}'")
                return sh
        return next(iter(sheets.values()))
    if path.suffix.lower() == ".csv":
        # автоматично визначає роздільник (, ; \t)
        return pd.read_csv(path, sep=None, engine="python")
    if path.suffix.lower() == ".tsv":
        return pd.read_csv(path, sep="\t")
    raise ValueError(f"Непідтримуваний формат: {path}")


def normalize_id(name) -> str:
    """Нормалізує назву файлу, щоб рядки різних методів збігалися."""
    s = str(name).strip().replace("\\", "/").split("/")[-1].lower()
    s = re.sub(r"\.(txt|text|md|docx?)$", "", s)
    # PoS-версії текстів мають суфікс: "..._8571chars_output.txt" -> той самий текст, що "..._8571chars.txt"
    return re.sub(r"[_\-](output|pos|tagged|postag)$", "", s)


def find_column(df: pd.DataFrame, candidates):
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None


def load_method_table(path: Path, method: str) -> pd.DataFrame:
    df = read_table(path)
    df.columns = [str(c).strip() for c in df.columns]
    id_col = find_column(df, ID_COLUMNS)
    variant = detect_variant(path.stem, method)
    if variant:   # "Avg. Path Length" -> "Avg. Path Length [w]" (крім спільних колонок)
        shared = {c.lower() for c in (section_of(method) or {}).get("shared") or []}
        df.columns = [c if c == id_col or c.lower() in shared or c.lower() in EXCLUDE_COLUMNS
                      or c.lower() in AUX_COLUMNS
                      else f"{c} [{variant}]" for c in df.columns]
    if id_col is None:
        print(f"  ! {path}: не знайдено колонки з назвою файлу, використовую номер рядка")
        df["_id"] = [f"row{i}" for i in range(len(df))]
    else:
        df["_id"] = df[id_col].map(normalize_id)
        is_sum = df["_id"].str.strip().str.rstrip(":").str.strip().isin(SUMMARY_ROWS) | df[id_col].isna()
        if is_sum.any():
            print(f"  - {path.parent.name}/{path.name}: пропущено рядки-підсумки {list(df.loc[is_sum, id_col])}")
            df = df[~is_sum]
    n_dup = df["_id"].duplicated().sum()
    if n_dup:
        print(f"  ! {path.name}: {n_dup} рядків-дублікатів за назвою файлу — залишаю перший запис")
    df = df.drop_duplicates("_id")

    for target, (num, den) in ((section_of(method) or {}).get("computed") or {}).items():
        low = {c.lower(): c for c in df.columns}
        tcol = low.get(target)
        if num in low and den in low and (tcol is None or pd.to_numeric(df[tcol], errors="coerce").isna().all()):
            a = pd.to_numeric(df[low[num]], errors="coerce")
            b = pd.to_numeric(df[low[den]], errors="coerce")
            df[tcol or target] = a / b.replace(0, np.nan)
            print(f"  - {path.parent.name}/{path.name}: '{tcol or target}' пораховано як '{low[num]}' / '{low[den]}'")
    wanted = section_features(method)
    if wanted is not None and variant is not None:   # лише параметри цього варіанта + спільні
        wanted = [w for w in wanted if not re.search(r"\[[^\]]+\]$", w) or w.endswith(f"[{variant.lower()}]")]
    if wanted is not None:
        lowmap = {c.lower(): c for c in df.columns}
        missing = [w for w in wanted if w.lower() not in lowmap]
        if missing:
            print(f"  ! {path.parent.name}/{path.name}: немає колонок {missing} "
                  f"(є: {[c for c in df.columns if c != '_id']}) — виправте 'features' у SECTIONS")
        wanted_l = {w.lower() for w in wanted}
    feats = {}
    for c in df.columns:
        if c == "_id" or c == id_col or c.lower() in EXCLUDE_COLUMNS:
            continue
        if wanted is not None and c.lower() not in wanted_l and \
                re.sub(r" \[[^\]]+\]$", "", c.lower()) not in AUX_COLUMNS:
            continue
        col = pd.to_numeric(df[c], errors="coerce")
        if col.notna().sum() < 3 or col.nunique(dropna=True) <= 1:
            continue  # нечислова або константна колонка
        feats[f"{method}:{c}"] = col.values
    if wanted is not None:
        order = [k for w in wanted for k in feats if short(k).lower() == w.lower()]
        feats = {k: feats[k] for k in order + [k for k in feats if k not in order]}
    out = pd.DataFrame(feats, index=df["_id"].values)
    out.index.name = "_id"
    return out


def _tokens(text):
    return [t for t in re.split(r"[_\-\s.()]+", text.lower()) if t]


def detect_method(stem: str, group: str) -> str:
    """Повертає 'dynamic', 'network', ... або 'dynamic_pos' тощо для PoS-файлів."""
    low, toks = stem.lower(), _tokens(stem)
    is_pos = any(t in POS_TOKENS for t in toks)
    for sec in SECTIONS:
        for k in sec["keys"]:
            if (len(k) >= 5 and k in low) or k in toks:
                return sec["key"] + ("_pos" if is_pos else "")
    names = {group.lower(), *DISPLAY_NAMES.keys(), "ai", *POS_TOKENS}
    rest = "_".join(t for t in toks if t not in names)
    return (rest + "_pos" if is_pos and rest else rest)  # "" -> визначимо пізніше


def section_info(method):
    """(номер, назва для графіків, назва папки) для методу."""
    base, is_pos = (method[:-4], True) if method.endswith("_pos") else (method, False)
    sec = next((x for x in SECTIONS if x["key"] == base), None)
    num, title = (sec["num"], sec["title"]) if sec else ("x", base)
    if is_pos:
        return POS_NUM, f"{POS_NUM} PoS: {title}", f"{POS_NUM}_pos_{base}"
    return num, f"{num} {title}", f"{num}_{base}"


def section_order(method):
    base, is_pos = (method[:-4], True) if method.endswith("_pos") else (method, False)
    idx = next((i for i, x in enumerate(SECTIONS) if x["key"] == base), len(SECTIONS))
    return (is_pos, idx, base)


def detect_variant(stem, method):
    """Позначка варіанта файлу (напр. 'unw' / 'w' для мережевих) або None."""
    sec = section_of(method)
    low = stem.lower()
    for key, tag in (sec or {}).get("variants") or []:
        if key.lower() in low:
            return tag
    return None


def sniff_method(path):
    """Впізнати програму за назвами колонок, якщо в назві файлу немає ключового слова
    (напр. "deepseek.xlsx" з колонками r_avg, gamma_avg -> розділ 1.4.1)."""
    try:
        cols = {re.sub(r" \[[^\]]+\]$", "", str(c).strip().lower()) for c in read_table(path).columns}
    except Exception:
        return None
    best, score = None, 0
    for sec in SECTIONS:
        feats = {re.sub(r" \[[^\]]+\]$", "", f) for f in (sec.get("features") or [])}
        k = len(feats & cols)
        if k > score and k >= min(2, len(feats)):
            best, score = sec["key"], k
    if best:
        print(f"  - {path.parent.name}/{path.name}: розпізнано за колонками як '{best}'")
    return best


def section_features(method):
    base = method[:-4] if method.endswith("_pos") else method
    sec = next((x for x in SECTIONS if x["key"] == base), None)
    return sec["features"] if sec else None


def section_of(method):
    base = method[:-4] if method.endswith("_pos") else method
    return next((x for x in SECTIONS if x["key"] == base), None)


def label(col):
    """Гарна назва параметра для графіків: r_avg -> R_avg, gammaw_avg -> γ_avg_w."""
    sec = section_of(method_of(col))
    labs = (sec or {}).get("labels") or {}
    return labs.get(short(col).lower(), short(col))


def word_type(col):
    """'Усі слова' / 'Ключові слова' (1.4.1) або 'Незважений граф' / 'Зважений граф' (1.4.2)."""
    sec = section_of(method_of(col))
    # R_avg_w / γ_avg_w — це усі слова, зважені за частотою (а не "ключові слова"),
    # тому для 1.4.1 жодної позначки не ставимо
    if (sec or {}).get("kinds"):
        return sec["kinds"].get(short(col).lower(), "")
    return ""


def lc_first(t):
    return t[:1].lower() + t[1:] if t else t


def kind_in_title(col):
    """Чи дописувати '(усі слова)' / '(зважений граф)' до назви параметра на графіках."""
    return (section_of(method_of(col)) or {}).get("kind_in_title", False)


def kind_header(col):
    return (section_of(method_of(col)) or {}).get("kind_header", "Слова")


def subgroup_of(col):
    sec = section_of(method_of(col))
    if (sec or {}).get("props"):
        return sec["props"].get(short(col).lower(), "")
    for title, *names in (sec or {}).get("subgroups") or []:
        if short(col).lower() in names:
            return title
    return ""


def is_aux(col):
    return re.sub(r" \[[^\]]+\]$", "", short(col).lower()) in AUX_COLUMNS


def load_all(root: Path, topics=None, methods=None):
    """Повертає dict: тема -> DataFrame (рядки = тексти, колонки = group + ознаки)."""
    data = {}
    for topic_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        topic = topic_dir.name
        if topics and topic not in topics:
            continue
        # 1) знаходимо файли і визначаємо метод кожного
        files = {}
        for group_dir in sorted(p for p in topic_dir.iterdir() if p.is_dir()):
            fl = [f for f in sorted(group_dir.iterdir())
                  if f.suffix.lower() in (".xlsx", ".xls", ".csv", ".tsv") and not f.name.startswith("~$")]
            if fl:
                files[group_dir.name] = [(f, detect_method(f.stem, group_dir.name)) for f in fl]
        for g, lst in files.items():   # файл без ключового слова: пробуємо впізнати за колонками
            files[g] = [(f, m or sniff_method(f) or "") for f, m in lst]
        known = {m for lst in files.values() for _, m in lst if m}
        for g, lst in files.items():
            # файл без зрозумілої назви (напр. "deepseek.xlsx"): якщо в темі лише один метод — це він
            fixed = []
            for f, m in lst:
                if not m:
                    m = next(iter(known)) if len(known) == 1 and len(lst) == 1 else f.stem
                fixed.append((f, m))
            files[g] = fixed
        # перевірка: чи є кожен метод у всіх групах
        # (детально — у таблиці "Прочитано текстів" після завантаження)

        # 2) завантажуємо
        frames = []
        for group, lst in files.items():
            parts = []
            for f, method in lst:
                if methods and method not in methods:
                    continue
                t = load_method_table(f, method)
                print(f"  {topic}/{group}/{f.name} -> метод '{method}': {len(t)} текстів, {t.shape[1]} ознак")
                parts.append(t)
            if not parts:
                continue
            if len(parts) > 1:
                ids = [set(p.index) for p in parts]
                common = set.intersection(*ids)
                if len(common) < 0.8 * max(len(i) for i in ids):
                    print(f"  ! {topic}/{group}: назви текстів у файлах різних програм збігаються лише для "
                          f"{len(common)} з {max(len(i) for i in ids)} — перевірте, що всі програми "
                          f"обробляли ті самі файли з тими самими назвами")
            merged = pd.concat(parts, axis=1, join="outer")
            merged = merged.loc[:, ~merged.columns.duplicated()]   # спільні колонки двох файлів — один раз
            merged.insert(0, "group", group)
            frames.append(merged)
        if frames:
            data[topic] = pd.concat(frames, axis=0)
            # підсумок: скільки текстів кожної групи прочитано для кожного розділу
            tab = {}
            for g, lst in files.items():
                for f, m in lst:
                    if methods and m not in methods:
                        continue
                    sub = data[topic][data[topic]["group"] == g]
                    cols = [c for c in sub.columns if c.startswith(m + ":") and not is_aux(c)]
                    n = int(sub[cols].notna().any(axis=1).sum()) if cols else 0
                    tab.setdefault(section_info(m)[1], {})[g] = n
            if tab:
                t = pd.DataFrame(tab).T.reindex(columns=list(files)).fillna(0).astype(int)
                t = t.loc[sorted(t.index)]
                print(f"\n  Прочитано текстів ({topic}):")
                print("  " + t.to_string().replace("\n", "\n  "))
                if (t == 0).any().any():
                    print("  (0 — у папці групи немає файлу цього розділу або його не вдалося розпізнати;\n"
                          "   такий розділ буде порівняно лише для груп, де є дані)")
    return data


def feature_columns(df):
    return [c for c in df.columns if ":" in c]


def method_of(col):
    return col.split(":", 1)[0]


def short(col):
    return col.split(":", 1)[1]


def palette_for(groups, ref):
    pal, k = {}, 0
    for g in groups:
        if g == ref:
            pal[g] = REF_COLOR
        else:
            pal[g] = OTHER_COLORS[k % len(OTHER_COLORS)]
            k += 1
    return pal


def ordered_groups(df, ref):
    gs = sorted(df["group"].unique())
    return ([ref] if ref in gs else []) + [g for g in gs if g != ref]


# ------------------------------- СТАТИСТИКА ------------------------------------
def cohen_d(a, b):
    """d > 0 означає, що середнє b (LLM) більше за a (людина)."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = math.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(b) - np.mean(a)) / sp if sp > 0 else np.nan


def fdr_bh(p):
    """Поправка Бенджаміні–Хохберга на множинні порівняння."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.minimum(ranked, 1)
    out[ok] = res
    return out


def auc_ci(theta, m, n, z=1.96):
    """95% довірчий інтервал для AUC (метод 5 з Newcombe R.G., Statistics in Medicine, 2006, 25:559–573).
    Дисперсія Хенлі–Мак-Ніла з N* = (m + n) / 2, інтервал score-типу (дисперсія рахується в
    точці межі, а не в точці оцінки), тому навіть при AUC = 1 нижня межа < 1."""
    if not (np.isfinite(theta) and m > 0 and n > 0):
        return np.nan, np.nan
    N = (m + n) / 2

    def var(t):
        if t <= 0 or t >= 1:
            return 0.0
        return t * (1 - t) / (m * n) * (1 + (N - 1) * (1 - t) / (2 - t) + (N - 1) * t / (1 + t))

    def f(t):
        return (theta - t) ** 2 - z * z * var(t)

    def root(a, b):                      # f(a) > 0, f(b) <= 0 (або навпаки) — бісекція
        fa = f(a)
        for _ in range(80):
            c = (a + b) / 2
            if (f(c) > 0) == (fa > 0):
                a, fa = c, f(c)
            else:
                b = c
        return (a + b) / 2

    lo = root(0.0, theta) if theta > 0 else 0.0
    hi = root(1.0, theta) if theta < 1 else 1.0
    return lo, hi


def compute_stats(df, ref):
    feats = feature_columns(df)
    rows = []
    others = [g for g in ordered_groups(df, ref) if g != ref]
    for other in others:
        for f in feats:
            a = df.loc[df.group == ref, f].dropna().values
            b = df.loc[df.group == other, f].dropna().values
            r = {"метод": method_of(f), "ознака": short(f), "позначення": label(f),
                 "підгрупа": subgroup_of(f), "колонка": f, "порівняння": f"{ref} vs {other}",
                 f"n_{ref}": len(a), f"n_{other}": len(b),
                 f"mean_{ref}": np.mean(a) if len(a) else np.nan,
                 f"std_{ref}": np.std(a, ddof=1) if len(a) > 1 else np.nan,
                 f"median_{ref}": np.median(a) if len(a) else np.nan,
                 f"mean_{other}": np.mean(b) if len(b) else np.nan,
                 f"std_{other}": np.std(b, ddof=1) if len(b) > 1 else np.nan,
                 f"median_{other}": np.median(b) if len(b) else np.nan}
            if len(a) >= 3 and len(b) >= 3:
                u, p_mw = stats.mannwhitneyu(b, a, alternative="two-sided")
                auc = u / (len(a) * len(b))
                # t > 0 означає, що середнє LLM більше, ніж у людини (той самий знак, що й d)
                t, p_t = stats.ttest_ind(b, a, equal_var=False)
                ks, p_ks = stats.ks_2samp(a, b)
                d = cohen_d(a, b)
                n = len(a) + len(b)
                g = d * (1 - 3 / (4 * n - 9))  # Hedges' g — поправка d на малу вибірку
                sd_avg = (np.std(a, ddof=1) + np.std(b, ddof=1)) / 2
                z = (np.mean(b) - np.mean(a)) / sd_avg if sd_avg > 0 else np.nan
                # надійне розрізнення: Z > 3 або Z < -3 (тобто |Z| > 3)
                r.update({"Z": z, "Z_надійно": bool(abs(z) > Z_THRESHOLD),
                          "схожість_%": p_t * 100})
                r.update({"t_Welch": t, "p_Welch_t": p_t, "p_MannWhitney": p_mw,
                          "cohen_d": d, "hedges_g": g, "cliff_delta": 2 * auc - 1,
                          "AUC": auc, "AUC_розділення": max(auc, 1 - auc), "KS": ks, "p_KS": p_ks,
                          f"Shapiro_p_{ref}": stats.shapiro(a[:5000]).pvalue,
                          "Shapiro_p_LLM": stats.shapiro(b[:5000]).pvalue})
            if "AUC_розділення" in r:
                lo, hi = auc_ci(r["AUC_розділення"], len(a), len(b))
                r.update({"AUC_ниж": lo, "AUC_верх": hi,
                          "AUC_показ": lo if RUN_AUC_MODE == "lower" else r["AUC_розділення"]})
            rows.append(r)
    res = pd.DataFrame(rows)
    if res.empty or "p_MannWhitney" not in res:
        return res
    # Поправка на множинні порівняння по ВСІХ тестах теми (усі моделі × усі ознаки)
    res["p_Welch_FDR"] = fdr_bh(res["p_Welch_t"].values)
    res["p_MW_FDR"] = fdr_bh(res["p_MannWhitney"].values)
    res["значуще"] = (res["p_Welch_FDR"] < ALPHA) & (res["p_MW_FDR"] < ALPHA)
    res["|d|"] = res["cohen_d"].abs()
    res["ефект"] = pd.cut(res["|d|"], [-1, 0.2, 0.5, 0.8, np.inf],
                          labels=["незначний", "малий", "середній", "великий"])
    return res.sort_values(["порівняння", "|d|"], ascending=[True, False])


def save_excel(sheets: dict, path: Path):
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for name, d in sheets.items():
            d.to_excel(w, sheet_name=name[:31], index=False)
            ws = w.sheets[name[:31]]
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 45)
            ws.freeze_panes = "A2"


# --------------------------------- ГРАФІКИ -------------------------------------
def p_label(p):
    if p is None or np.isnan(p):
        return ""
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield i // n, lst[i:i + n]


def grid(n):
    ncol = min(4, n)
    return math.ceil(n / ncol), ncol


@plot_kind("box")
def plot_box(df, feats, st, ref, title, path):
    groups = ordered_groups(df, ref)
    pal = palette_for(groups, ref)
    nr, nc = grid(len(feats))
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.4 * nr), squeeze=False)
    for ax, f in zip(axes.flat, feats):
        sub = df[["group", f]].dropna()
        sns.boxplot(data=sub, x="group", y=f, order=groups, palette=pal, ax=ax,
                    showfliers=False, width=0.55, boxprops=dict(alpha=0.55))
        sns.stripplot(data=sub, x="group", y=f, order=groups, palette=pal, ax=ax,
                      size=2, alpha=0.35, jitter=0.25)
        rows = st[st["колонка"] == f]
        sub_t = ""
        if len(rows) and "cohen_d" in rows:
            if len(rows) == 1:
                r = rows.iloc[0]
                sub_t = f"d={r['cohen_d']:+.2f}, {p_label(r['p_Welch_FDR'])}"
            else:  # кілька моделей: d для кожної, * = значуще після FDR
                sub_t = "d: " + " / ".join(f"{r['cohen_d']:+.2f}{'*' if r['значуще'] else ''}"
                                          for _, r in rows.iterrows())
        ax.set_title(f"{label(f)}\n{sub_t}", fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in list(axes.flat)[len(feats):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


@plot_kind("density")
def plot_density(df, feats, ref, title, path):
    groups = ordered_groups(df, ref)
    pal = palette_for(groups, ref)
    nr, nc = grid(len(feats))
    fig, axes = plt.subplots(nr, nc, figsize=(3.8 * nc, 3.0 * nr), squeeze=False)
    for ax, f in zip(axes.flat, feats):
        for g in groups:
            v = df.loc[df.group == g, f].dropna()
            if len(v) < 3:
                continue
            ax.hist(v, bins=30, density=True, alpha=0.25, color=pal[g])
            if v.std() > 0:
                sns.kdeplot(v, ax=ax, color=pal[g], lw=1.8, label=f"{g} (n={len(v)})")
        ax.set_title(label(f), fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(feats):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


@plot_kind("vs_length")
def plot_vs_length(df, feats, length_col, ref, title, path):
    groups = ordered_groups(df, ref)
    pal = palette_for(groups, ref)
    feats = [f for f in feats if f != length_col]
    if not feats:
        return
    nr, nc = grid(len(feats))
    fig, axes = plt.subplots(nr, nc, figsize=(3.8 * nc, 3.2 * nr), squeeze=False)
    for ax, f in zip(axes.flat, feats):
        for g in groups:
            s = df.loc[df.group == g, [length_col, f]].dropna()
            ax.scatter(s[length_col], s[f], s=6, alpha=0.4, color=pal[g], label=g)
        rho, p = stats.spearmanr(df[length_col], df[f], nan_policy="omit")
        ax.set_title(f"{label(f)}  (ρ={rho:.2f})", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel(short(length_col), fontsize=8)
        ax.legend(fontsize=7, markerscale=2)
    for ax in list(axes.flat)[len(feats):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _kde_panel(ax, a, b, ref, other, pal, row, xlabel, show_rug=True):
    for v, g in ((a, ref), (b, other)):
        if len(v) > 2 and np.std(v) > 0:
            sns.kdeplot(v, ax=ax, color=pal[g], lw=2.2, fill=True, alpha=0.35, label=g, cut=3)
    if show_rug:
        ylim = ax.get_ylim()[1]
        for v, g in ((a, ref), (b, other)):
            alpha = 0.9 if len(v) <= 40 else max(0.15, 40 / len(v))
            ax.vlines(v, 0, ylim * 0.05, color=pal[g], lw=1.6 if len(v) <= 40 else 0.8, alpha=alpha)
    txt = ""
    if row is not None:
        txt = (f"t-stat (Welch): {row['t_Welch']:.2f}\n"
               f"p-value: {row['p_Welch_t']:.2e}\n"
               f"Cohen's d: {row['cohen_d']:+.2f}\n"
               f"Mean {ref}: {np.mean(a):.3f}  (n={len(a)})\n"
               f"Mean {other}: {np.mean(b):.3f}  (n={len(b)})")
        if not row["значуще"]:
            txt += "\nрізниця НЕзначуща"
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="black", alpha=0.9))
    ax.set_title(f"{ref} vs {other}", fontsize=13)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Щільність")
    ax.grid(ls="--", alpha=0.5)
    ax.legend(title="Текст", loc="upper right")


@plot_kind("kde")
def plot_kde_ttest(df, f, st, ref, topic, kdir):
    """Графіки у стилі 'NL vs модель': KDE + rug + t-тест.
    Зберігає: окремий файл для кожної пари, панель з усіма парами, і накладання всіх груп."""
    groups = ordered_groups(df, ref)
    pal = palette_for(groups, ref)
    others = [g for g in groups if g != ref]
    a = df.loc[df.group == ref, f].dropna().values
    name = f.replace(":", "_")
    xlabel = f"Середнє значення {label(f)}"
    (kdir / "pairs").mkdir(parents=True, exist_ok=True)

    def row_for(o):
        r = st[(st["колонка"] == f) & (st["порівняння"] == f"{ref} vs {o}")]
        return r.iloc[0] if len(r) and "t_Welch" in r else None

    # 1) окремі пари
    for o in (others if "pairs" in RUN_KDE_VARIANTS else []):
        b = df.loc[df.group == o, f].dropna().values
        fig, ax = plt.subplots(figsize=(10, 5.5))
        _kde_panel(ax, a, b, ref, o, pal, row_for(o), xlabel)
        fig.tight_layout()
        fig.savefig(kdir / "pairs" / f"{name}__{ref}_vs_{o}.png", bbox_inches="tight")
        plt.close(fig)

    # 2) усі пари поруч зі спільною віссю X
    if len(others) > 1 and "panels" in RUN_KDE_VARIANTS:
        fig, axes = plt.subplots(1, len(others), figsize=(6.5 * len(others), 5), sharex=True)
        for ax, o in zip(axes, others):
            b = df.loc[df.group == o, f].dropna().values
            _kde_panel(ax, a, b, ref, o, pal, row_for(o), xlabel)
        fig.suptitle(f"{topic}: {label(f)}", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(kdir / f"{name}__panels.png", bbox_inches="tight")
        plt.close(fig)

    # 3) усі групи на одному графіку
    if "all" not in RUN_KDE_VARIANTS:
        return
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for g in groups:
        v = df.loc[df.group == g, f].dropna()
        if len(v) > 2 and v.std() > 0:
            sns.kdeplot(v, ax=ax, color=pal[g], lw=2.4 if g == ref else 2.0, fill=g == ref,
                        alpha=0.25 if g == ref else 1.0, label=f"{g} (n={len(v)}, mean={v.mean():.3f})", cut=3)
    ax.set_title(f"{topic}: {label(f)} — усі групи", fontsize=13)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Щільність")
    ax.grid(ls="--", alpha=0.5)
    ax.legend(title="Текст")
    fig.tight_layout()
    fig.savefig(kdir / f"{name}__all.png", bbox_inches="tight")
    plt.close(fig)


def method_colors(methods):
    cmap = plt.get_cmap("tab10")
    return {m: cmap(i % 10) for i, m in enumerate(sorted(methods))}


def _stat_text(row, ref, other, a, b):
    if row is None:
        return ""
    txt = (f"t-stat (Welch): {row['t_Welch']:.2f}\n"
           f"p-value: {row['p_Welch_t']:.2e}\n"
           f"Cohen's d: {row['cohen_d']:+.2f}\n"
           f"Mean {ref}: {np.mean(a):.3f}  (n={len(a)})\n"
           f"Mean {other}: {np.mean(b):.3f}  (n={len(b)})")
    if not row["значуще"]:
        txt += "\nрізниця НЕзначуща"
    return txt


def plot_compare(df, f, st, ref, topic, cdir, kind):
    """Порівняльні графіки іншого виду (means / boxplot / violin / hist / ecdf).
    means/boxplot/violin — усі групи на одному графіку + окремі пари;
    hist/ecdf — окремі пари NL vs модель і всі пари поруч."""
    groups = ordered_groups(df, ref)
    pal = palette_for(groups, ref)
    others = [g for g in groups if g != ref]
    cdir.mkdir(parents=True, exist_ok=True)
    name = f.replace(":", "_")
    vals = {g: df.loc[df.group == g, f].dropna().values for g in groups}
    lab = label(f)
    rng = np.random.default_rng(0)

    def row_for(o):
        r = st[(st["колонка"] == f) & (st["порівняння"] == f"{ref} vs {o}")]
        return r.iloc[0] if len(r) and "t_Welch" in r else None

    def draw(ax, gs, with_text=True):
        if kind in ("means", "boxplot", "violin"):
            data = [vals[g] for g in gs]
            pos = np.arange(len(gs))
            if kind == "violin":
                vp = ax.violinplot(data, pos, showmedians=True, widths=0.75)
                for body, g in zip(vp["bodies"], gs):
                    body.set_facecolor(pal[g]); body.set_edgecolor(pal[g]); body.set_alpha(0.45)
                for k in ("cmedians", "cmins", "cmaxes", "cbars"):
                    vp[k].set_color("black"); vp[k].set_linewidth(1)
            if kind == "boxplot":
                bp = ax.boxplot(data, positions=pos, widths=0.5, patch_artist=True, showfliers=False)
                for box, g in zip(bp["boxes"], gs):
                    box.set_facecolor(pal[g]); box.set_alpha(0.45)
                for med in bp["medians"]:
                    med.set_color("black"); med.set_linewidth(2)
            for k, g in enumerate(gs):
                v = vals[g]
                ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=8,
                           alpha=0.25 if len(v) > 50 else 0.7, color=pal[g], zorder=3)
                if kind == "means" and len(v) > 1:
                    ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                    ax.errorbar(k, v.mean(), yerr=ci, fmt="o", ms=11, capsize=8, lw=2.5,
                                color=pal[g], mec="black", zorder=4)
            if kind == "means":
                ax.axhline(vals[ref].mean(), color=pal[ref], ls="--", lw=1, alpha=0.7)
            ax.set_xticks(pos, [f"{g}\n(n={len(vals[g])})" for g in gs])
            ax.set_ylabel(f"Значення {lab}")
            # зірочки значущості над моделями
            top = max(np.max(vals[g]) for g in gs)
            span = top - min(np.min(vals[g]) for g in gs)
            for k, g in enumerate(gs):
                r = row_for(g) if g != ref else None
                if r is not None:
                    ax.text(k, top + span * 0.04, f"{stars(r['p_Welch_FDR'])}\nd={r['cohen_d']:+.2f}",
                            ha="center", va="bottom", fontsize=9)
            ax.set_ylim(top - span * 1.08, top + span * 0.22)
        else:  # hist / ecdf — лише пара
            o = gs[1]
            a, b = vals[ref], vals[o]
            if kind == "hist":
                bins = np.histogram_bin_edges(np.concatenate([a, b]), bins=25)
                for v, g in ((a, ref), (b, o)):
                    w = np.ones_like(v) / len(v) * 100
                    ax.hist(v, bins=bins, weights=w, alpha=0.5, color=pal[g], edgecolor="white", label=g)
                    ax.axvline(v.mean(), color=pal[g], ls="--", lw=2)
                ax.set_ylabel("Частка текстів, %")
            else:
                for v, g in ((a, ref), (b, o)):
                    x = np.sort(v)
                    ax.step(x, np.arange(1, len(x) + 1) / len(x) * 100, where="post", lw=2.2,
                            color=pal[g], label=g)
                    ax.axvline(np.median(v), color=pal[g], ls=":", lw=1.5)
                ax.axhline(50, color="grey", ls=":", lw=1)
                ax.set_ylabel("Частка текстів зі значенням ≤ x, %")
            ax.set_xlabel(f"Значення {lab}")
            ax.legend(title="Текст", loc="lower right" if kind == "ecdf" else "upper right")
            if with_text:
                ax.text(0.02, 0.97, _stat_text(row_for(o), ref, o, a, b), transform=ax.transAxes,
                        va="top", fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="black", alpha=0.9))
        ax.grid(ls="--", alpha=0.5)

    names = {"means": "середнє ± 95% ДІ", "boxplot": "box-plot", "violin": "violin-plot",
             "hist": "гістограма", "ecdf": "накопичений розподіл (ECDF)"}
    note = {"means": "\n* p<0.05, ** p<0.01, *** p<0.001 (FDR); пунктир — середнє NL",
            "boxplot": "\nящик — 50% текстів, лінія — медіана, вуса — основний розкид; * — значущість (FDR)",
            "violin": "\nширина — скільки текстів має таке значення; риска — медіана; * — значущість (FDR)",
            "hist": "", "ecdf": "\nкрива зсунута вправо = значення більші; пунктир — медіана"}[kind]
    # окремі пари
    for o in others:
        fig, ax = plt.subplots(figsize=(10, 5.5) if kind in ("hist", "ecdf") else (6.5, 5.5))
        draw(ax, [ref, o])
        ax.set_title(f"{ref} vs {o}: {lab}", fontsize=13)
        if kind in ("means", "boxplot", "violin"):
            r = row_for(o)
            if r is not None:
                ax.text(0.02, 0.02, f"t={r['t_Welch']:.2f}, p={r['p_Welch_t']:.2e}", transform=ax.transAxes,
                        fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="grey", alpha=0.9))
        fig.tight_layout()
        fig.savefig(cdir / f"{name}__{ref}_vs_{o}.png", bbox_inches="tight")
        plt.close(fig)
    # зведений рисунок
    if kind in ("means", "boxplot", "violin"):
        fig, ax = plt.subplots(figsize=(2.3 * len(groups) + 2, 5.5))
        draw(ax, groups)
        ax.set_title(f"{topic}: {lab} — {names[kind]}{note}", fontsize=11)
    else:
        fig, axes = plt.subplots(1, len(others), figsize=(6.5 * len(others), 5), sharex=True, squeeze=False)
        for ax, o in zip(axes.flat, others):
            draw(ax, [ref, o])
            ax.set_title(f"{ref} vs {o}", fontsize=13)
        fig.suptitle(f"{topic}: {lab} — {names[kind]}{note}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(cdir / f"{name}__all.png", bbox_inches="tight")
    plt.close(fig)


def _auc_cell(r):
    return f"AUC = {r['AUC_показ']:.3f}\nZ = {r['Z']:+.1f}"


def auc_cbar_label(n_topics=1):
    what = "AUC, нижня межа 95% ДІ" if RUN_AUC_MODE == "lower" else "AUC"
    if n_topics > 1:
        return (f"{what}, середнє по темах;  Z = k/N — у скількох темах Z > {Z_THRESHOLD:g} "
                f"або Z < −{Z_THRESHOLD:g}")
    return f"{what} (0.5 — не розрізняє, 1.0 — розрізняє ідеально)"


def _bold_cells(ax, mask):
    """Жирний шрифт у клітинках heatmap, де |Z| > Z_THRESHOLD (mask — DataFrame bool)."""
    cells = [(i, j) for i in range(mask.shape[0]) for j in range(mask.shape[1])]
    for txt in ax.texts:
        x, y = txt.get_position()
        i, j = int(y), int(x)
        if 0 <= i < mask.shape[0] and 0 <= j < mask.shape[1] and bool(mask.iat[i, j]):
            txt.set_fontweight("bold")


def texts_word(n):
    """1 текст, 2 тексти, 5 текстів, 21 текст, 23 тексти."""
    n = int(n)
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} текст"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} тексти"
    return f"{n} текстів"


@plot_kind("section_box")
def plot_section_boxes(df, mf, st, ref, title, path):
    """Головний рисунок розділу: усі параметри як панелі, у кожній — box-plot + тексти-точки
    для NL і кожної моделі; над моделлю — значущість, Cohen's d і AUC."""
    groups = ordered_groups(df, ref)
    pal = palette_for(groups, ref)
    nc = 2 if len(mf) == 4 else 4 if len(mf) % 4 == 0 else min(len(mf), 3)
    nr = math.ceil(len(mf) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(1.6 * len(groups) * nc + 1, 4.6 * nr), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, f in zip(axes.flat, mf):
        vals = [df.loc[df.group == g, f].dropna().values for g in groups]
        pos = np.arange(len(groups))
        bp = ax.boxplot(vals, positions=pos, widths=0.55, patch_artist=True, showfliers=False)
        for box, g in zip(bp["boxes"], groups):
            box.set_facecolor(pal[g]); box.set_alpha(0.45)
        for med in bp["medians"]:
            med.set_color("black"); med.set_linewidth(2)
        for k, (g, v) in enumerate(zip(groups, vals)):
            ax.scatter(k + rng.uniform(-0.17, 0.17, len(v)), v, s=7,
                       alpha=0.2 if len(v) > 50 else 0.75, color=pal[g], zorder=3)
        ax.axhline(np.median(vals[0]), color=pal[ref], ls="--", lw=1, alpha=0.6)
        nonempty = [v for v in vals if len(v)]
        if not nonempty:
            continue
        top = max(v.max() for v in nonempty)
        bot = min(v.min() for v in nonempty)
        # кілька дуже великих значень (викидів) стискають усі ящики в лінію —
        # тоді обрізаємо вісь по вусах і підписуємо, скільки точок не вмістилось
        wh = []
        for v in nonempty:
            q1, q3 = np.percentile(v, [25, 75])
            wh.append((max(v.min(), q1 - 1.5 * (q3 - q1)), min(v.max(), q3 + 1.5 * (q3 - q1))))
        wl, whh = min(w[0] for w in wh), max(w[1] for w in wh)
        if RUN_CLIP_OUTLIERS and top > whh + 2 * (whh - wl):
            # межа трохи вище вусів: ящики лишаються читабельними, видно частину "хвоста"
            top, bot = whh + 0.5 * (whh - wl), min(bot, wl)
        span = top - bot
        for k, g in enumerate(groups[1:], start=1):
            r = st[(st["колонка"] == f) & (st["порівняння"] == f"{ref} vs {g}")]
            if len(r) and "cohen_d" in r:
                r = r.iloc[0]
                ok = abs(r["Z"]) > Z_THRESHOLD
                auc_sign = "≥" if RUN_AUC_MODE == "lower" else "="
                ax.text(k, top + span * 0.03, f"Z={r['Z']:+.2f}"
                        f"\nAUC{auc_sign}{r['AUC_показ']:.3f}", ha="center", va="bottom", fontsize=8,
                        fontweight="bold" if ok else "normal",
                        color="black" if ok else "grey")
        ax.set_ylim(bot - span * 0.06, top + span * 0.22)
        ax.set_xticks(pos, groups, fontsize=9)
        wt = word_type(f)
        sg = subgroup_of(f)
        ax.set_title(label(f), fontsize=12, fontweight="bold")
        ax.grid(axis="y", ls="--", alpha=0.5)
    for ax in list(axes.flat)[len(mf):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


@plot_kind("auc_map")
def plot_auc_text_vs_pos(st, title, path, n_topics=1):
    """ГОЛОВНА МАТРИЦЯ: той самий параметр у звичайному тексті і в PoS-представленні поруч.
    Рядки — параметри, стовпці — модель × (текст, PoS). Клітинка: AUC і Z
    (для кількох тем — середні по темах і в скількох темах |Z| > Z_THRESHOLD).
    Повертає True, якщо матрицю побудовано (є і текстові, і PoS-результати)."""
    s = st.dropna(subset=["AUC_показ"]).copy()
    if s.empty or not s["метод"].str.endswith("_pos").any() or s["метод"].str.endswith("_pos").all():
        return False
    s["модель"] = s["порівняння"].str.split(" vs ").str[1]
    s["база"] = s["метод"].str.replace(r"_pos$", "", regex=True)
    s["вид"] = np.where(s["метод"].str.endswith("_pos"), "PoS", "текст")

    def row_name(r):
        wt = word_type(r["колонка"])
        return f"{section_info(r['база'])[0]}  {r['позначення']}" + \
            (f"  ({lc_first(wt)})" if wt and kind_in_title(r["колонка"]) else "")

    def row_key(r):
        order = (section_of(r["база"]) or {}).get("features") or []
        k = order.index(r["ознака"].lower()) if r["ознака"].lower() in order else 99
        return (section_order(r["база"]), k)

    s["рядок"] = s.apply(row_name, axis=1)
    s["_k"] = s.apply(row_key, axis=1)
    rows = list(dict.fromkeys(s.sort_values("_k")["рядок"]))
    models = list(dict.fromkeys(s["модель"]))
    cols = [(m, v) for m in models for v in ("текст", "PoS")]
    val = pd.DataFrame(np.nan, index=rows, columns=pd.MultiIndex.from_tuples(cols))
    ann = pd.DataFrame("", index=rows, columns=val.columns)
    bold = pd.DataFrame(False, index=rows, columns=val.columns)
    agg = s.groupby(["рядок", "модель", "вид"]).agg(auc=("AUC_показ", "mean"), z=("Z", "mean"),
                                                   k=("Z_надійно", "sum")).reset_index()
    for _, r in agg.iterrows():
        key = (r["рядок"], (r["модель"], r["вид"]))
        val.loc[key] = r["auc"]
        if n_topics > 1:   # середні по темах + у скількох темах |Z| > порогу
            ann.loc[key] = f"AUC = {r['auc']:.3f}\nZ = {int(r['k'])}/{n_topics}"
            bold.loc[key] = r["k"] > n_topics / 2
        else:
            ann.loc[key] = f"AUC = {r['auc']:.3f}\nZ = {r['z']:+.1f}"
            bold.loc[key] = bool(r["k"])
    val.columns = [f"{m}\n{v}" for m, v in cols]
    ann.columns = val.columns
    fig, ax = plt.subplots(figsize=(1.9 * len(cols) + 4.5, 0.6 * len(rows) + 2.8))
    ax.grid(False)
    sns.heatmap(val, cmap="RdYlGn", vmin=0.5, vmax=1.0, annot=ann, fmt="", ax=ax,
                linewidths=1, linecolor="white", annot_kws={"fontsize": 9},
                cbar_kws={"label": auc_cbar_label(n_topics)})
    bold.columns = val.columns
    _bold_cells(ax, bold)
    for i in range(2, len(cols), 2):          # межі між моделями
        ax.axvline(i, color="black", lw=2.5)
    secs = [r.split("  ")[0] for r in rows]   # межі між розділами
    for i in range(1, len(secs)):
        if secs[i] != secs[i - 1]:
            ax.axhline(i, color="black", lw=2)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelrotation=0, labelsize=9)
    ax.tick_params(axis="x", labelsize=10)
    ax.xaxis.tick_top()
    ax.set_title(title, fontsize=11, fontweight="bold", pad=34)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


@plot_kind("auc_map")
def plot_auc_map(st, title, path, n_topics=1):
    """Карта 'параметр × модель'. Клітинка — AUC: наскільки добре один параметр відрізняє
    тексти моделі від текстів людини (0.5 — ніяк, 1.0 — ідеально). Стрілка: у LLM більше/менше."""
    s = st.dropna(subset=["AUC_показ"]).copy()
    if s.empty:
        return
    s["модель"] = s["порівняння"].str.split(" vs ").str[1]
    def row_name(r):
        wt = word_type(r["колонка"])
        pos = " [PoS]" if r["метод"].endswith("_pos") else ""
        return f"{section_info(r['метод'])[0]}  {r['позначення']}{pos}" + \
            (f"  ({lc_first(wt)})" if wt and kind_in_title(r["колонка"]) else "")

    def row_key(r):
        feats_order = (section_of(r["метод"]) or {}).get("features") or []
        k = feats_order.index(r["ознака"].lower()) if r["ознака"].lower() in feats_order else 99
        return (section_order(r["метод"]), k)

    s["рядок"] = s.apply(row_name, axis=1)
    s["_k"] = s.apply(row_key, axis=1)
    rows = list(dict.fromkeys(s.sort_values("_k")["рядок"]))
    cols = list(dict.fromkeys(s["модель"]))
    if n_topics > 1:   # середнє по темах + у скількох темах значуще
        agg = s.groupby(["рядок", "модель"]).agg(auc=("AUC_показ", "mean"), z=("Z", "mean"),
                                                 k=("Z_надійно", "sum")).reset_index()
        val = agg.pivot(index="рядок", columns="модель", values="auc").reindex(index=rows, columns=cols)
        ann = agg.assign(t=lambda x: x.apply(
            lambda r: f"AUC = {r['auc']:.3f}\nZ = {int(r['k'])}/{n_topics}", axis=1)
        ).pivot(index="рядок", columns="модель", values="t").reindex(index=rows, columns=cols)
        bold = (agg.pivot(index="рядок", columns="модель", values="k").reindex(index=rows, columns=cols)
                > n_topics / 2).fillna(False)
    else:
        val = s.pivot_table(index="рядок", columns="модель", values="AUC_показ").reindex(index=rows, columns=cols)
        ann = s.assign(t=s.apply(_auc_cell, axis=1)).pivot(index="рядок", columns="модель", values="t") \
            .reindex(index=rows, columns=cols)
        bold = s.pivot_table(index="рядок", columns="модель", values="Z_надійно", aggfunc="max") \
            .reindex(index=rows, columns=cols).fillna(False).astype(bool)
    fig, ax = plt.subplots(figsize=(2.3 * len(cols) + 4.5, 0.62 * len(rows) + 2.6))
    ax.grid(False)
    sns.heatmap(val, cmap="RdYlGn", vmin=0.5, vmax=1.0, annot=ann.fillna(""), fmt="", ax=ax,
                linewidths=1, linecolor="white", annot_kws={"fontsize": 9},
                cbar_kws={"label": auc_cbar_label(n_topics)})
    _bold_cells(ax, bold)
    # лінії між розділами
    secs = [r.split("  ")[0] for r in rows]
    for i in range(1, len(secs)):
        if secs[i] != secs[i - 1]:
            ax.axhline(i, color="black", lw=2)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelrotation=0, labelsize=10)
    ax.tick_params(axis="x", labelsize=11)
    ax.xaxis.tick_top()
    ax.set_title(title, fontsize=11, fontweight="bold", pad=28)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


@plot_kind("effect_sizes")
def plot_effect_sizes(st, title, path, top=30):
    if "cohen_d" not in st:
        return
    s = st.dropna(subset=["cohen_d"]).copy()
    if s.empty:
        return
    comps = s["порівняння"].unique()
    mc = method_colors(s["метод"].unique())
    fig, axes = plt.subplots(1, len(comps), figsize=(7 * len(comps), 0.32 * min(top, len(s)) + 2), squeeze=False)
    for ax, comp in zip(axes.flat, comps):
        d = s[s["порівняння"] == comp].nlargest(top, "|d|").iloc[::-1]
        labels = list(d["позначення"]) if d["метод"].nunique() == 1 else \
            [f"{section_info(m)[0]}: {f}" for m, f in zip(d["метод"], d["позначення"])]
        bars = ax.barh(labels, d["cohen_d"], color=[mc[m] for m in d["метод"]])
        for b, sig in zip(bars, d["значуще"]):
            b.set_alpha(1.0 if sig else 0.35)
        for x in (-0.8, -0.5, -0.2, 0.2, 0.5, 0.8):
            ax.axvline(x, color="grey", ls=":", lw=0.8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Cohen's d  (>0: більше у LLM)")
        ax.set_title(comp)
        ax.tick_params(axis="y", labelsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in mc.values()]
    fig.legend(handles, [section_info(m)[1] for m in mc], loc="lower center", ncol=min(6, len(mc)), bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title + "\n(бліді стовпці — незначущі після FDR-поправки)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def multivar_features(feats):
    return [f for f in feats if short(f).lower() not in MULTIVAR_EXCLUDE]


def prepare_matrix(df, feats, max_nan=0.3):
    X = df[feats]
    X = X.loc[:, X.isna().mean() <= max_nan]
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    return X


@plot_kind("pca")
def plot_pca(df, feats, ref, title, path):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X = prepare_matrix(df, feats)
    if X.shape[1] < 2:
        return
    Z = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2).fit(Z)
    P = pca.transform(Z)
    groups = ordered_groups(df, ref)
    pal = palette_for(groups, ref)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    for g in groups:
        m = (df["group"] == g).values
        ax1.scatter(P[m, 0], P[m, 1], s=10, alpha=0.5, color=pal[g], label=f"{g} (n={m.sum()})")
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax1.legend()
    ax1.set_title("Проєкція текстів")
    # Внесок ознак у PC1/PC2
    load = pd.DataFrame(pca.components_.T, index=X.columns, columns=["PC1", "PC2"])
    load["mag"] = np.hypot(load.PC1, load.PC2)
    load = load.nlargest(15, "mag").iloc[::-1]
    y = np.arange(len(load))
    ax2.barh(y - 0.2, load.PC1, 0.4, label="PC1")
    ax2.barh(y + 0.2, load.PC2, 0.4, label="PC2")
    ax2.set_yticks(y, load.index, fontsize=8)
    ax2.legend()
    ax2.set_title("Найбільші навантаження ознак")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


@plot_kind("correlation")
def plot_correlation(df, feats, title, path, max_feats=40):
    X = prepare_matrix(df, feats)
    if X.shape[1] < 2:
        return
    if X.shape[1] > max_feats:  # беремо найбільш варіативні
        X = X[(X.std() / X.mean().abs().replace(0, np.nan)).nlargest(max_feats).index]
    C = X.corr(method="spearman")
    n = C.shape[0]
    fig, ax = plt.subplots(figsize=(0.38 * n + 3, 0.38 * n + 2))
    sns.heatmap(C, cmap="RdBu_r", vmin=-1, vmax=1, center=0, square=True, ax=ax,
                annot=n <= 15, fmt=".2f", annot_kws={"size": 7}, cbar_kws={"shrink": 0.6})
    ax.tick_params(labelsize=7)
    ax.grid(False)
    ax.set_title(title + " (Спірмен)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------- КЛАСИФІКАЦІЯ ----------------------------------
def classify(df, feats, ref, folds=5, seed=42):
    """5-кратна крос-валідація: людина (0) vs решта груп у df (1)."""
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    y = (df["group"] != ref).astype(int).values
    if min(np.bincount(y, minlength=2)) < folds * 2:
        return None, None
    X = prepare_matrix(df, feats)
    if X.shape[1] == 0:
        return None, None
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    models = {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                               random_state=seed, n_jobs=-1),
    }
    res = {}
    for name, m in models.items():
        sc = cross_validate(m, X.values, y, cv=cv, scoring=["roc_auc", "balanced_accuracy", "f1"])
        res[name] = {k: sc[f"test_{k}"].mean() for k in ("roc_auc", "balanced_accuracy", "f1")}
        res[name].update({f"{k}_std": sc[f"test_{k}"].std() for k in ("roc_auc", "balanced_accuracy")})
    rf = models["RandomForest"].fit(X.values, y)
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return res, imp


@plot_kind("classification")
def plot_classification(cls_df, title, path):
    if cls_df.empty:
        return
    models = list(cls_df["модель"].unique())
    nrow = cls_df["набір ознак"].nunique() * cls_df["порівняння"].nunique()
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 0.35 * nrow + 2.5), squeeze=False)
    for ax, model in zip(axes.flat, models):
        d = cls_df[cls_df["модель"] == model]
        metric, lab = "roc_auc", f"ROC AUC — {model}"
        p = d.pivot(index="набір ознак", columns="порівняння", values=metric)
        e = d.pivot(index="набір ознак", columns="порівняння", values=f"{metric}_std")
        p.plot.barh(ax=ax, xerr=e, capsize=3, alpha=0.85)
        ax.axvline(0.5, color="black", ls="--", lw=0.8)
        ax.set_xlim(0.4, 1.0)
        ax.set_xlabel(lab)
        ax.set_ylabel("")
        for patch in ax.patches:
            w = patch.get_width()
            if np.isfinite(w) and w > 0.42:
                ax.text(0.405, patch.get_y() + patch.get_height() / 2, f"{w:.3f}",
                        va="center", fontsize=8, color="white", fontweight="bold")
        ax.legend(fontsize=8, loc="lower right", framealpha=0.95)
    fig.suptitle(title + " (5-кратна крос-валідація)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


@plot_kind("importance")
def plot_importance(imp, title, path, top=25):
    if imp is None or imp.empty:
        return
    imp = imp.head(top).iloc[::-1]
    mc = method_colors({method_of(i) for i in imp.index})
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(imp) + 1.5))
    ax.barh(imp.index, imp.values, color=[mc[method_of(i)] for i in imp.index])
    ax.set_xlabel("Важливість (Random Forest, Gini)")
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------- ЗВЕДЕННЯ ТЕМ ----------------------------------
@plot_kind("summary")
def plot_summary_heatmap(mat, title, path, cmap, center=None, vmin=None, vmax=None, fmt=".2f", cbar=""):
    if mat.empty:
        return
    h, w = mat.shape
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * w + 3), max(3, 0.45 * h + 2)))
    sns.heatmap(mat, cmap=cmap, center=center, vmin=vmin, vmax=vmax, annot=w <= 30, fmt=fmt,
                annot_kws={"size": 7}, ax=ax, cbar_kws={"label": cbar})
    ax.set_xticklabels(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
    ax.grid(False)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------- ГОЛОВНЕ -------------------------------------
def stars(p):
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < ALPHA else "н.з."


@plot_kind("overview")
def plot_section_overview(df, mf, st, ref, title, path):
    """Одна сітка на весь розділ: рядки = параметри, стовпці = моделі (NL vs модель)."""
    groups = ordered_groups(df, ref)
    pal = palette_for(groups, ref)
    others = [g for g in groups if g != ref]
    nr, nc = len(mf), len(others)
    fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 2.9 * nr), squeeze=False)
    for i, f in enumerate(mf):
        a = df.loc[df.group == ref, f].dropna().values
        for j, o in enumerate(others):
            ax = axes[i, j]
            b = df.loc[df.group == o, f].dropna().values
            for v, g in ((a, ref), (b, o)):
                if len(v) > 2 and np.std(v) > 0:
                    sns.kdeplot(v, ax=ax, color=pal[g], lw=1.8, fill=True, alpha=0.35, cut=3, label=g)
            ymax = ax.get_ylim()[1]
            ax.vlines(b, 0, ymax * 0.06, color=pal[o], lw=1, alpha=0.8)
            r = st[(st["колонка"] == f) & (st["порівняння"] == f"{ref} vs {o}")]
            if len(r) and "t_Welch" in r:
                r = r.iloc[0]
                ax.text(0.02, 0.96, f"t={r['t_Welch']:+.2f}\np={r['p_Welch_FDR']:.1e} {stars(r['p_Welch_FDR'])}"
                        f"\nd={r['cohen_d']:+.2f}", transform=ax.transAxes, va="top", fontsize=8,
                        bbox=dict(boxstyle="round", fc="white", ec="grey", alpha=0.9))
            ax.set_ylabel(label(f) if j == 0 else "", fontsize=11, fontweight="bold")
            ax.set_xlabel("")
            ax.tick_params(labelsize=7)
            ax.grid(ls="--", alpha=0.4)
            if i == 0:
                ax.set_title(f"{ref} vs {o}", fontsize=12)
                ax.legend(fontsize=7, loc="upper right")
    # підписи підгруп ліворуч
    for title_sg in dict.fromkeys(subgroup_of(f) for f in mf):
        if not title_sg:
            continue
        rows = [i for i, f in enumerate(mf) if subgroup_of(f) == title_sg]
        y0 = axes[rows[0], 0].get_position().y1
        y1 = axes[rows[-1], 0].get_position().y0
        fig.text(0.002, (y0 + y1) / 2, title_sg, rotation=90, va="center", ha="left",
                 fontsize=10, color="dimgray", fontweight="bold")
    fig.suptitle(title + "\n(p — з поправкою FDR; * p<0.05, ** p<0.01, *** p<0.001, н.з. — незначуще)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0.025, 0, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


@plot_kind("means_ci")
def plot_means_ci(df, mf, st, ref, title, path):
    """Середнє ± 95% довірчий інтервал кожної групи; зірочки — значущість відносно NL."""
    groups = ordered_groups(df, ref)
    pal = palette_for(groups, ref)
    nr, nc = grid(len(mf))
    nc = min(nc, 2)
    nr = math.ceil(len(mf) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(5.8 * nc, 3.8 * nr), squeeze=False)
    for ax, f in zip(axes.flat, mf):
        ref_mean = df.loc[df.group == ref, f].mean()
        ax.axhline(ref_mean, color=pal[ref], ls="--", lw=1, alpha=0.7)
        for k, g in enumerate(groups):
            v = df.loc[df.group == g, f].dropna()
            if len(v) < 2:
                continue
            ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            ax.errorbar(k, v.mean(), yerr=ci, fmt="o", ms=9, capsize=6, lw=2, color=pal[g])
            ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.18, 0.18, len(v)),
                       v, s=6, alpha=0.18 if len(v) > 50 else 0.45, color=pal[g])
            if g != ref:
                r = st[(st["колонка"] == f) & (st["порівняння"] == f"{ref} vs {g}")]
                if len(r) and "p_Welch_FDR" in r:
                    ax.annotate(f"{stars(r['p_Welch_FDR'].iloc[0])}\nd={r['cohen_d'].iloc[0]:+.2f}",
                                (k, v.mean() + ci), xytext=(0, 6), textcoords="offset points",
                                ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(groups)), groups)
        sg = subgroup_of(f)
        ax.set_title(f"{label(f)}" + (f"  —  {sg}" if sg else ""), fontsize=10)
        lo, hi = df[f].min(), df[f].max()
        pad = (hi - lo) * 0.12
        ax.set_ylim(lo - pad * 0.5, hi + pad)
    for ax in list(axes.flat)[len(mf):]:
        ax.axis("off")
    fig.suptitle(title + "\nсереднє ± 95% ДІ; пунктир — середнє NL; * p<0.05, ** p<0.01, *** p<0.001 (FDR)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


@plot_kind("planes")
def plot_subgroup_planes(df, mf, ref, sec, title, path):
    """Площини 'всі слова' vs 'ключові слова' і 'кластеризація' vs 'кореляції'."""
    sgs = (sec or {}).get("subgroups") or []
    col = {short(f).lower(): f for f in mf}
    planes = []
    for sg_title, x, y in sgs:                      # всі слова -> ключові слова
        if x in col and y in col:
            planes.append((col[x], col[y], sg_title + ": усі слова vs ключові"))
    if len(sgs) >= 2:                               # кластеризація vs кореляції
        (t1, a1, w1), (t2, a2, w2) = sgs[:2]
        for xa, ya, nm in ((a1, a2, "усі слова"), (w1, w2, "ключові слова")):
            if xa in col and ya in col:
                planes.append((col[xa], col[ya], f"{t1.split(' (')[0]} vs {t2.split(' (')[0]}: {nm}"))
    if not planes:
        return
    groups = ordered_groups(df, ref)
    pal = palette_for(groups, ref)
    nc = min(2, len(planes))
    nr = math.ceil(len(planes) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(6.5 * nc, 5.2 * nr), squeeze=False)
    for ax, (fx, fy, t) in zip(axes.flat, planes):
        for g in groups:
            s_ = df.loc[df.group == g, [fx, fy]].dropna()
            ax.scatter(s_[fx], s_[fy], s=10 if g == ref else 22, alpha=0.3 if g == ref else 0.75,
                       color=pal[g], label=g, edgecolor="none" if g == ref else "white", lw=0.4)
            if len(s_) > 2:
                ax.errorbar(s_[fx].mean(), s_[fy].mean(), xerr=s_[fx].std(), yerr=s_[fy].std(),
                            fmt="X", ms=12, color=pal[g], mec="black", capsize=4, lw=1.5)
        if "усі слова vs ключові" in t:
            lo = min(df[fx].quantile(0.01), df[fy].quantile(0.01))
            hi = max(df[fx].quantile(0.99), df[fy].quantile(0.99))
            ax.plot([lo, hi], [lo, hi], color="grey", ls=":", lw=1, label="y = x")
        ax.set_xlabel(label(fx))
        ax.set_ylabel(label(fy))
        ax.set_title(t, fontsize=10)
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(planes):]:
        ax.axis("off")
    fig.suptitle(title + "\n(хрестик — середнє групи ± std)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def thesis_table(df, mf, st, ref):
    """Таблиця для тексту диплома: параметр | NL | модель (mean±std, t, p, d, висновок) ..."""
    groups = ordered_groups(df, ref)
    rows = []
    for f in mf:
        r = {"Слова": word_type(f), "Властивість": subgroup_of(f), "Параметр": label(f)}
        a = df.loc[df.group == ref, f].dropna()
        r[f"{ref}: mean ± std (n={len(a)})"] = f"{a.mean():.4f} ± {a.std():.4f}"
        for g in groups[1:]:
            b = df.loc[df.group == g, f].dropna()
            x = st[(st["колонка"] == f) & (st["порівняння"] == f"{ref} vs {g}")]
            r[f"{g}: mean ± std (n={len(b)})"] = f"{b.mean():.4f} ± {b.std():.4f}"
            if len(x) and "t_Welch" in x:
                x = x.iloc[0]
                r[f"{g}: t"] = round(x["t_Welch"], 2)
                r[f"{g}: p (FDR)"] = f"{x['p_Welch_FDR']:.2e}"
                r[f"{g}: d"] = round(x["cohen_d"], 2)
                r[f"{g}: висновок"] = ("відрізняється" if x["значуще"] else "не відрізняється") + \
                    (f", {x['ефект']} ефект" if x["значуще"] else "") + \
                    ("" if not x["значуще"] else (", у LLM більше" if x["cohen_d"] > 0 else ", у LLM менше"))
        rows.append(r)
    return pd.DataFrame(rows)


def mean_values(df, mf, ref):
    """Головна таблиця: середнє та std кожного параметра в кожній групі."""
    groups = ordered_groups(df, ref)
    rows = []
    for f in mf:
        r = {"Параметр": label(f)}
        if word_type(f):
            r[kind_header(f)] = word_type(f)
        if subgroup_of(f):
            r["Властивість"] = subgroup_of(f)
        for g in groups:
            v = df.loc[df.group == g, f].dropna()
            r[f"{g} mean"] = round(v.mean(), 4)
            r[f"{g} std"] = round(v.std(), 4)          # вибіркове std (ділення на n-1)
            r[f"{g} median"] = round(v.median(), 4)    # стійка до викидів
        rows.append(r)
    t = pd.DataFrame(rows)
    n = {g: int(df.loc[df.group == g, mf[0]].notna().sum()) for g in groups}
    t.loc[len(t), "Параметр"] = "Кількість текстів: " + ", ".join(f"{g} = {k}" for g, k in n.items())
    return t


def stats_table(st, mf, ref):
    """Статистика для кожної пари NL vs модель: T, p-value, ймовірність схожості, Z, AUC."""
    rows = []
    for f in mf:
        for _, r in st[st["колонка"] == f].iterrows():
            if "Z" not in r or pd.isna(r.get("Z")):
                continue
            other = r["порівняння"].split(" vs ")[1]
            rows.append({
                "Параметр": label(f),
                "Модель": other,
                f"Середнє {ref}": round(r[f"mean_{ref}"], 4),
                "Середнє LLM": round(r[f"mean_{other}"], 4),
                f"SD {ref}": round(r[f"std_{ref}"], 4),
                "SD LLM": round(r[f"std_{other}"], 4),
                "T-статистика": round(r["t_Welch"], 3),
                "p-value": float(f"{r['p_Welch_t']:.3e}"),
                "Ймовірність схожості, %": round(r["схожість_%"], 2),
                "Z": round(r["Z"], 3),
                "Висновок за Z": ("надійне розрізнення" if r["Z_надійно"] else "немає надійного розрізнення"),
                "AUC": round(r["AUC_розділення"], 3),
                "AUC 95% ДІ, нижня межа": round(r["AUC_ниж"], 3),
                "AUC 95% ДІ, верхня межа": round(r["AUC_верх"], 3),
            })
    return pd.DataFrame(rows)


def text_values(df, mf):
    """Значення параметрів для кожного тексту (групи по черзі), стовпці підписані 'усі/ключові'."""
    out = df[["group"] + mf].copy()
    out.insert(0, "текст", out.index)
    out = out.rename(columns={"group": "група"})
    out.columns = [c if c in ("текст", "група") else
                   f"{label(c)} ({lc_first(word_type(c))})" if word_type(c) and kind_in_title(c) else label(c)
                   for c in out.columns]
    return out.reset_index(drop=True)


@plot_kind("summary")
def plot_section_summary(summ, title, path):
    """Теплові карти: розділ 1.4.x × модель — ROC AUC і частка значущих параметрів."""
    if summ.empty:
        return
    panels = [("частка значущих", "Частка значущих параметрів", "Reds", 0, 1, ".0%"),
              ("max |d|", "Найбільший |Cohen's d|", "Purples", 0, 2, ".2f")]
    if "AUC (LogReg)" in summ and summ["AUC (LogReg)"].notna().any():
        panels.insert(0, ("AUC (LogReg)", "ROC AUC класифікатора", "YlGn", 0.5, 1, ".2f"))
    fig, axes = plt.subplots(1, len(panels),
                             figsize=(4.2 * len(panels) + 2, 0.5 * summ["розділ"].nunique() + 2))
    for ax, (col, lab, cmap, vmin, vmax, fmt) in zip(np.atleast_1d(axes), panels):
        m = summ.pivot_table(index="розділ", columns="модель", values=col, sort=False)
        sns.heatmap(m, annot=True, fmt=fmt, cmap=cmap, vmin=vmin, vmax=vmax, ax=ax, cbar=False,
                    annot_kws={"size": 9}, linewidths=0.5)
        ax.set_title(lab, fontsize=10)
        ax.grid(False)
        ax.set_xlabel("")
        ax.set_ylabel("")
        if ax is not np.atleast_1d(axes)[0]:
            ax.set_yticklabels([])
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def analyze_topic(topic, df, ref, tdir: Path, feature_filter=None, do_cls=True):
    """tdir — папка звіту цієї теми."""
    tdir.mkdir(parents=True, exist_ok=True)
    feats = feature_columns(df)
    if feature_filter:
        feats = [f for f in feats if short(f) in feature_filter or f in feature_filter or is_aux(f)]
    groups = ordered_groups(df, ref)
    print(f"\n=== Тема: {topic} | групи: {df.group.value_counts().to_dict()}")
    if ref not in groups:
        print(f"  ! немає групи '{ref}' (знайдено папки: {groups}). "
              f"Змініть RUN_REF_GROUP на назву папки з природними текстами.")
        return None, None
    if len(groups) < 2:
        print("  ! потрібно мінімум 2 групи")
        return None, None
    cnt = df.groupby("group")[feats].count()
    good = [f for f in feats if cnt.loc[ref, f] >= 3 and (cnt.drop(index=ref)[f] >= 3).any()]
    bad = sorted(set(feats) - set(good))
    if bad:
        print(f"  ! пропущено {len(bad)} ознак, яких немає одночасно у '{ref}' та хоча б одній моделі: "
              f"{bad[:6]}{' ...' if len(bad) > 6 else ''}")
    feats = good
    main = [f for f in feats if not is_aux(f)]
    aux = [f for f in feats if is_aux(f)]
    if not main:
        print("  ! немає спільних параметрів для порівняння — тему пропущено")
        return None, None
    df = df[["group"] + feats]
    others = [g for g in groups if g != ref]

    st = compute_stats(df[["group"] + main], ref)          # FDR — лише по параметрах дослідження
    st_aux = compute_stats(df[["group"] + aux], ref) if aux else pd.DataFrame()
    st.insert(0, "розділ", st["метод"].map(lambda m: section_info(m)[1]))
    methods = list(dict.fromkeys(method_of(f) for f in main))
    methods.sort(key=section_order)

    # ---------- по кожному розділу 1.4.x окрема папка ----------
    thesis_tables = {}
    for m in methods:
        num, stitle, folder = section_info(m)
        sdir = tdir / folder
        sdir.mkdir(parents=True, exist_ok=True)
        mf = [f for f in main if method_of(f) == m]
        _order = [x.lower() for x in (section_features(m) or [])]
        mf.sort(key=lambda f: _order.index(short(f).lower()) if short(f).lower() in _order else 999)
        sst = st[st["метод"] == m]
        print(f"  {stitle}: {[short(f) for f in mf]}")
        for k, part in chunks(mf, FEATURES_PER_FIGURE):
            suf = f"_{k + 1}" if len(mf) > FEATURES_PER_FIGURE else ""
            plot_box(df, part, sst, ref, f"{topic} — {stitle}", sdir / f"box{suf}.png")
            plot_density(df, part, ref, f"{topic} — {stitle}: розподіли", sdir / f"density{suf}.png")
        length_col = next((f for f in aux if method_of(f) == m and short(f).lower() in LENGTH_COLUMNS), None)
        if length_col:
            for k, part in chunks(mf, FEATURES_PER_FIGURE):
                suf = f"_{k + 1}" if len(mf) > FEATURES_PER_FIGURE else ""
                plot_vs_length(df, part, length_col, ref, f"{topic} — {stitle}: залежність від довжини",
                               sdir / f"vs_length{suf}.png")
        for f in mf:
            plot_kde_ttest(df, f, st, ref, f"{topic} — {stitle}", sdir / "kde")
            for kind in ("means", "boxplot", "violin", "hist", "ecdf"):
                if kind in RUN_PLOTS:
                    plot_compare(df, f, st, ref, f"{topic} — {stitle}", sdir / kind, kind)
        plot_section_boxes(df, mf, st, ref, f"{topic} — {stitle}", sdir / f"{folder}_box.png")
        plot_effect_sizes(sst, f"{topic} — {stitle}: розмір ефекту", sdir / "effect_sizes.png")
        plot_section_overview(df, mf, st, ref, f"{topic} — {stitle}", sdir / "overview.png")
        plot_means_ci(df, mf, st, ref, f"{topic} — {stitle}", sdir / "means_ci.png")
        plot_subgroup_planes(df, mf, ref, section_of(m), f"{topic} — {stitle}", sdir / "planes.png")
        tt = thesis_table(df, mf, st, ref)
        thesis_tables[f"таблиця_{num}" + ("_pos" if m.endswith("_pos") else "")] = tt
        tsheets = {"Разом": tt}
        if tt["Слова"].ne("").any():          # окремі аркуші: усі слова / ключові слова
            for wt in ("Усі слова", "Ключові слова"):
                part = tt[tt["Слова"] == wt].drop(columns="Слова")
                if len(part):
                    tsheets[wt] = part
            tsheets["Разом"] = tt.sort_values("Слова", key=lambda x: x.map(
                {"Усі слова": 0, "Ключові слова": 1}), kind="stable")
        tsheets["Значення по текстах"] = text_values(df, mf)
        if RUN_FULL_EXCEL:
            save_excel(tsheets, sdir / f"table_{folder}.xlsx")
        save_excel({"Середні значення": mean_values(df, mf, ref),
                    "Статистика": stats_table(st, mf, ref),
                    "Значення по текстах": text_values(df, mf)}, sdir / f"values_{folder}.xlsx")

    # одна компактна матриця "текст vs PoS"; якщо PoS-результатів немає — звичайна матриця
    if not plot_auc_text_vs_pos(st, f"{topic}: розрізнення {ref} і LLM (текст vs PoS)",
                                tdir / f"auc_map_{topic}.png"):
        plot_auc_map(st, f"{topic}: розрізнення {ref} і LLM", tdir / f"auc_map_{topic}.png")

    # службові колонки (довжина, словник) — перевірка однорідності вибірок
    if aux:
        first = {}
        for f in aux:
            first.setdefault(short(f).lower(), f)
        plot_box(df, list(first.values()), st_aux, ref, f"{topic}: довжина і словник текстів",
                 tdir / "length_check.png")

    # ---------- загальні графіки теми ----------
    plot_effect_sizes(st, f"{topic}: розмір ефекту всіх параметрів", tdir / "effect_sizes_all.png", top=60)
    plot_pca(df, main, ref, f"{topic}: PCA параметрів", tdir / "pca.png")
    plot_correlation(df, main, f"{topic}: кореляції параметрів", tdir / "correlation.png")

    cls_rows, imp = [], None
    if do_cls:
        sets = {section_info(m)[1]: [f for f in main if method_of(f) == m] for m in methods}
        txt = [f for f in main if not method_of(f).endswith("_pos")]
        pos = [f for f in main if method_of(f).endswith("_pos")]
        if len(methods) > 1:
            if txt and pos:
                sets["Усі параметри тексту"] = txt
                sets["Усі параметри PoS"] = pos
            sets["УСІ РАЗОМ"] = main
        comps = {o: df[df.group.isin([ref, o])] for o in others}
        if len(others) > 1:
            comps["усі LLM"] = df
        for o, sub in comps.items():
            for name, fs in sets.items():
                res, im = classify(sub, fs, ref)
                if res is None:
                    continue
                if o == list(comps)[-1] and name == list(sets)[-1]:
                    imp = im
                for model, r in res.items():
                    cls_rows.append({"тема": topic, "порівняння": f"{ref} vs {o}", "набір ознак": name,
                                     "модель": model, **r})
    cls_df = pd.DataFrame(cls_rows)
    if not cls_df.empty:
        plot_classification(cls_df, f"{topic}: класифікація {ref} vs LLM", tdir / "classification.png")
        plot_importance(imp, f"{topic}: важливість параметрів", tdir / "feature_importance.png")

    # ---------- зведення по розділах ----------
    summ_rows = []
    for (sec, comp), g in st.groupby(["розділ", "порівняння"], sort=False):
        best = g.loc[g["|d|"].idxmax()] if g["|d|"].notna().any() else None
        r = {"тема": topic, "розділ": sec, "модель": comp.split(" vs ", 1)[1], "параметрів": len(g),
             "значущих": int(g["значуще"].sum()), "частка значущих": g["значуще"].mean(),
             "max |d|": g["|d|"].max(), "найсильніший параметр": best["позначення"] if best is not None else ""}
        if not cls_df.empty:
            c = cls_df[(cls_df["порівняння"] == comp) & (cls_df["набір ознак"] == sec)]
            for model in ("LogReg", "RandomForest"):
                v = c.loc[c["модель"] == model, "roc_auc"]
                r[f"AUC ({model})"] = v.iloc[0] if len(v) else np.nan
        summ_rows.append(r)
    order = {section_info(m)[1]: i for i, m in enumerate(methods)}
    summ = pd.DataFrame(summ_rows)
    summ = summ.sort_values("розділ", key=lambda x: x.map(order), kind="stable")
    plot_section_summary(summ, f"{topic}: підсумок по розділах 1.4", tdir / "summary_sections.png")

    sheets = {"підсумок_розділів": summ, **thesis_tables, "статистика": st}
    if len(st_aux):
        sheets["довжина_словник"] = st_aux
    desc = df.groupby("group")[feats].describe().T.reset_index()
    desc.columns = ["ознака", "показник"] + list(desc.columns[2:])
    sheets["описова"] = desc
    if not cls_df.empty:
        sheets["класифікація"] = cls_df
    if imp is not None:
        sheets["важливість_RF"] = imp.rename("importance").reset_index().rename(columns={"index": "ознака"})
    if RUN_FULL_EXCEL:
        save_excel(sheets, tdir / f"stats_{topic}.xlsx")

    print(f"  значущих (FDR<{ALPHA}): {int(st['значуще'].sum())} з {len(st)}")
    for _, r in summ.iterrows():
        auc = f"  AUC={r['AUC (LogReg)']:.2f}" if "AUC (LogReg)" in r and pd.notna(r["AUC (LogReg)"]) else ""
        print(f"   {r['розділ']:<32} vs {r['модель']:<9} значущих {r['значущих']}/{r['параметрів']}, "
              f"max|d|={r['max |d|']:.2f} ({r['найсильніший параметр']}){auc}")
    return st.assign(тема=topic), cls_df


def display(g):
    return DISPLAY_NAMES.get(str(g).lower(), g)


def align_sizes(df, ref, topic, tdir):
    """Вирівнювання за розміром файлів:
    1) лишаємо тексти розміром у RUN_SIZE_RANGE_KB (усі групи);
    2) з природних текстів по одному відкидаємо найбільший (або найменший), доки середній
       розмір NL не зрівняється з середнім розміром усіх згенерованих текстів."""
    if not RUN_SIZE_RANGE_KB and not RUN_MATCH_MEAN_SIZE:
        return df
    cols = [c for c in df.columns if ":" in c and not method_of(c).endswith("_pos")
            and short(c).lower() in SIZE_COLUMNS]
    cols.sort(key=lambda c: SIZE_COLUMNS.index(short(c).lower()))   # спершу дані стисливості
    if not cols:
        print("  ! вирівнювання за розміром пропущено: немає колонки з розміром файлу "
              "(потрібні результати стисливості або повторюваності для звичайного тексту)")
        return df
    size = (df[cols].bfill(axis=1).iloc[:, 0] / KB).to_numpy(dtype=float)
    grp = df["group"].to_numpy()
    keep = ~np.isnan(size)
    if (~keep).sum():
        print(f"  - {int((~keep).sum())} текст(ів) без даних про розмір — виключено")
    if RUN_SIZE_RANGE_KB:
        lo, hi = RUN_SIZE_RANGE_KB
        keep &= (size >= lo) & (size <= hi)
    removed = 0
    is_ref = grp == ref
    if RUN_MATCH_MEAN_SIZE and (keep & is_ref).sum() > 3 and (keep & ~is_ref).sum() > 0:
        target = size[keep & ~is_ref].mean()
        pos = np.where(keep & is_ref)[0]
        pos = pos[np.argsort(size[pos])]          # NL за зростанням розміру
        while len(pos) > 3 and abs(size[pos].mean() - target) > RUN_SIZE_TOLERANCE_KB:
            new = pos[:-1] if size[pos].mean() > target else pos[1:]
            if abs(size[new].mean() - target) >= abs(size[pos].mean() - target):
                break
            pos = new
            removed += 1
        keep &= ~is_ref | np.isin(np.arange(len(df)), pos)

    def summary(mask):
        x = pd.DataFrame({"group": grp[mask], "kb": size[mask]})
        g = x.groupby("group")["kb"]
        return pd.DataFrame({"n": g.size(), "mean, КБ": g.mean().round(2),
                             "min, КБ": g.min().round(1), "max, КБ": g.max().round(1)})
    print("  Розмір текстів до вирівнювання:\n  " +
          summary(~np.isnan(size)).to_string().replace("\n", "\n  "))
    print(f"  Після вирівнювання (діапазон {RUN_SIZE_RANGE_KB} КБ"
          + (f"; з NL додатково відкинуто {removed} для рівності середніх" if RUN_MATCH_MEAN_SIZE else "")
          + "):\n  " + summary(keep).to_string().replace("\n", "\n  "))
    for g, n in pd.Series(grp[keep]).value_counts().items():
        if n < 10:
            print(f"  ! у групі {g} після вирівнювання лише {n} текст(ів)")
    # список текстів: які використано
    tdir.mkdir(parents=True, exist_ok=True)
    lst = pd.DataFrame({"текст": df.index, "група": grp, "розмір, КБ": np.round(size, 2),
                        "використано": np.where(keep, "так", "ні")})
    save_excel({"Розміри": summary(keep).reset_index().rename(columns={"group": "група"}),
                "Тексти": lst.sort_values(["група", "використано", "текст"], ascending=[True, False, True])
                .reset_index(drop=True)}, tdir / f"texts_selected_{topic}.xlsx")
    return df[keep]


def param_name(col):
    """Назва параметра для зведеної таблиці: "1.4.1 R_avg", "1.4.1 R_avg [PoS]"."""
    m = method_of(col)
    base = m[:-4] if m.endswith("_pos") else m
    return f"{section_info(base)[0]} {label(col)}" + (" [PoS]" if m.endswith("_pos") else "")


def round_table(t):
    """4 знаки після коми; p-value і ймовірність схожості — 3 значущі цифри (дуже малі числа не стають 0)."""
    sci = [c for c in ("p-value", "Ймовірність схожості, %") if c in t.columns]
    num = [c for c in t.select_dtypes("number").columns if c not in sci]
    t[num] = t[num].astype(float).round(4)
    for c in sci:
        t[c] = [float(f"{x:.3e}") if pd.notna(x) else x for x in t[c]]
    return t


def all_topics_excel(frames, all_st, ref, path):
    """Один Excel з усіма даними і підсумками по всіх темах:
      Підсумок           — середнє і SD кожного параметра по ВСІХ текстах усіх тем (об'єднано),
                           T-статистика, p-value, ймовірність схожості, Z, AUC з 95% ДІ,
                           середній AUC по темах і в скількох темах |Z| > порогу;
      Середні по темах   — середнє і SD кожної групи в кожній темі;
      Статистика по темах — усі статистичні показники кожної теми;
      Усі тексти         — значення всіх параметрів для кожного тексту (усі програми в одній таблиці)."""
    if not frames:
        return
    cols = list(dict.fromkeys(c for st in all_st for c in st["колонка"]))
    cols.sort(key=lambda c: (section_order(method_of(c))[1], section_order(method_of(c))[0],
                             ((section_features(method_of(c)) or []) + [short(c).lower()]).index(short(c).lower())
                             if short(c).lower() in (section_features(method_of(c)) or []) else 99))
    parts = []
    for topic, df in frames:
        d = df.reindex(columns=["group"] + cols).copy()
        d.insert(0, "текст", d.index)
        d.insert(0, "тема", topic)
        parts.append(d.reset_index(drop=True))
    big = pd.concat(parts, ignore_index=True)
    n_topics = len(frames)

    # ---- об'єднана статистика (кожна модель окремо + усі LLM разом) ----
    pooled = big[["group"] + cols]
    st_all = compute_stats(pooled, ref)
    llm = pooled.assign(group=np.where(pooled["group"] == ref, ref, "Усі LLM"))
    st_all = pd.concat([st_all, compute_stats(llm, ref)], ignore_index=True)
    S = pd.concat(all_st, ignore_index=True)
    rows = []
    groups = ordered_groups(big, ref)
    for c in cols:
        for other in [g for g in groups if g != ref] + ["Усі LLM"]:
            r = st_all[(st_all["колонка"] == c) & (st_all["порівняння"] == f"{ref} vs {other}")]
            if not len(r) or "Z" not in r or pd.isna(r["Z"].iloc[0]):
                continue
            r = r.iloc[0]
            per = S[(S["колонка"] == c) & (S["порівняння"] == f"{ref} vs {other}")] if other != "Усі LLM" \
                else S[S["колонка"] == c]
            k = int(per["Z_надійно"].sum()) if other != "Усі LLM" else np.nan
            rows.append({
                "Параметр": param_name(c),
                "Модель": other,
                f"n {ref}": int(r[f"n_{ref}"]), "n LLM": int(r[f"n_{other}"]),
                f"Середнє {ref}": r[f"mean_{ref}"], f"SD {ref}": r[f"std_{ref}"],
                "Середнє LLM": r[f"mean_{other}"], "SD LLM": r[f"std_{other}"],
                "T-статистика": r["t_Welch"], "p-value": r["p_Welch_t"],
                "Ймовірність схожості, %": r["схожість_%"],
                "Z": r["Z"],
                "Висновок за Z": "надійне розрізнення" if r["Z_надійно"] else "немає надійного розрізнення",
                "AUC": r["AUC_розділення"],
                "AUC 95% ДІ, нижня межа": r["AUC_ниж"], "AUC 95% ДІ, верхня межа": r["AUC_верх"],
                "AUC (показаний), середнє по темах": per["AUC_показ"].mean() if other != "Усі LLM" else np.nan,
                f"Тем з |Z| > {Z_THRESHOLD:g}": f"{k}/{n_topics}" if other != "Усі LLM" else "",
            })
    summary = round_table(pd.DataFrame(rows))

    # ---- середнє і SD по темах ----
    long = big.melt(id_vars=["тема", "group"], value_vars=cols, var_name="колонка").dropna(subset=["value"])
    agg = long.groupby(["колонка", "тема", "group"])["value"].agg(["mean", "std", "count"]).reset_index()
    wide = agg.pivot_table(index=["колонка", "тема"], columns="group", values=["mean", "std", "count"])
    wide.columns = [f"{'Середнє' if a == 'mean' else 'SD' if a == 'std' else 'n'} {g}" for a, g in wide.columns]
    order = [f"{a} {g}" for g in groups for a in ("n", "Середнє", "SD") if f"{a} {g}" in wide.columns]
    wide = wide[order].reset_index()
    wide.insert(0, "Параметр", wide.pop("колонка").map(param_name))
    wide = wide.round(4)

    # ---- статистика по темах ----
    keep = ["тема", "колонка", "порівняння", f"mean_{ref}", f"std_{ref}", "t_Welch", "p_Welch_t", "схожість_%",
            "Z", "Z_надійно", "AUC_розділення", "AUC_ниж", "AUC_верх"]
    per_topic = S[[c for c in keep if c in S.columns]].copy()
    per_topic.insert(1, "Параметр", per_topic.pop("колонка").map(param_name))
    per_topic["Модель"] = per_topic.pop("порівняння").str.split(" vs ").str[1]
    per_topic["Висновок за Z"] = np.where(per_topic.pop("Z_надійно"), "надійне розрізнення",
                                          "немає надійного розрізнення")
    per_topic = per_topic.rename(columns={
        f"mean_{ref}": f"Середнє {ref}", f"std_{ref}": f"SD {ref}", "t_Welch": "T-статистика",
        "p_Welch_t": "p-value", "схожість_%": "Ймовірність схожості, %", "AUC_розділення": "AUC",
        "AUC_ниж": "AUC 95% ДІ, нижня межа", "AUC_верх": "AUC 95% ДІ, верхня межа"})
    llm_stats = S.apply(lambda r: pd.Series({"Середнє LLM": r.get(f"mean_{r['порівняння'].split(' vs ')[1]}"),
                                             "SD LLM": r.get(f"std_{r['порівняння'].split(' vs ')[1]}")}), axis=1)
    per_topic.insert(4, "Середнє LLM", llm_stats["Середнє LLM"].values)
    per_topic.insert(5, "SD LLM", llm_stats["SD LLM"].values)
    first = ["тема", "Параметр", "Модель"]
    per_topic = per_topic[first + [c for c in per_topic.columns if c not in first]]
    per_topic = round_table(per_topic)

    # ---- усі тексти ----
    texts = big.rename(columns={"group": "група", **{c: param_name(c) for c in cols}})

    save_excel({"Підсумок": summary, "Середні по темах": wide, "Статистика по темах": per_topic,
                "Усі тексти": texts}, path)
    print(f"  Зведений Excel по всіх темах: {path}")


def camel(name):
    """sport -> Sport, football_news -> FootballNews"""
    return "".join(p[:1].upper() + p[1:] for p in re.split(r"[_\-\s]+", str(name)) if p)


def topic_dir(out: Path, topic):
    """report/reportSport (або report/sport, якщо RUN_REPORT_PER_TOPIC = False)."""
    return out / f"{out.name}{camel(topic)}" if RUN_REPORT_PER_TOPIC else out / topic


def summary_dir(out: Path):
    return out / f"{out.name}AllTopics" if RUN_REPORT_PER_TOPIC else out


def run(root, out, ref, topics=None, methods=None, features=None, do_cls=True, length_range=None):
    import traceback
    root, out = Path(root), Path(out)
    print(f"Читаю дані з {root} ...")
    data = load_all(root, topics, methods)
    if not data:
        sys.exit("Не знайдено жодних даних. Перевірте структуру папок (див. опис на початку файлу).")

    ref = display(ref)
    all_st, all_cls, done, failed, frames = [], [], [], [], []
    for i, (topic, df) in enumerate(data.items(), 1):
        print(f"\n################ Тема {i}/{len(data)}: {topic} ################")
        df["group"] = df["group"].map(display)
        df = align_sizes(df, ref, topic, topic_dir(out, topic))
        if length_range:
            lc = next((c for c in feature_columns(df) if short(c).lower() in LENGTH_COLUMNS), None)
            if lc:
                lo, hi = length_range
                before = df.group.value_counts().to_dict()
                df = df[df[lc].between(lo, hi)]
                print(f"  фільтр довжини {lo}–{hi}: {before} -> {df.group.value_counts().to_dict()}")
        try:
            st, cls = analyze_topic(topic, df, ref, topic_dir(out, topic), features, do_cls)
            done.append(topic)
            if st is not None and len(st):
                frames.append((topic, df))
        except Exception:
            # помилка в одній темі не зупиняє решту
            print(f"  !!! Помилка в темі '{topic}' — її пропущено. Подробиці:")
            traceback.print_exc()
            failed.append(topic)
            continue
        if st is not None and len(st):
            all_st.append(st)
        if cls is not None and len(cls):
            all_cls.append(cls)

    sheets = {}
    base_out = out
    out = summary_dir(out)          # куди класти зведення по всіх темах
    out.mkdir(parents=True, exist_ok=True)
    try:
        all_topics_excel(frames, all_st, ref, out / "all_topics_results.xlsx")
    except Exception:
        print("  !!! Не вдалося зібрати зведений Excel по всіх темах:")
        traceback.print_exc()
    if all_st:
        S = pd.concat(all_st)
        if len(all_st) > 1:
            title_all = f"Усі теми ({len(all_st)}): розрізнення {ref} і LLM (текст vs PoS)"
            if not plot_auc_text_vs_pos(S, title_all, out / "auc_map_all_topics.png", n_topics=len(all_st)):
                plot_auc_map(S, f"Усі теми ({len(all_st)}): розрізнення {ref} і LLM",
                             out / "auc_map_all_topics.png", n_topics=len(all_st))
        if "cohen_d" in S:
            S["тема: порівняння"] = S["тема"] + ": " + S["порівняння"]
            mat = S.pivot_table(index="тема: порівняння", columns="колонка", values="cohen_d", sort=False)
            lim = np.nanmax(np.abs(mat.values)) if mat.size else 1
            plot_summary_heatmap(mat, "Cohen's d по темах (>0: більше у LLM)", out / "summary_effects.png",
                                 "RdBu_r", center=0, vmin=-lim, vmax=lim, cbar="Cohen's d")
            sheets["cohen_d"] = mat.reset_index()
            sheets["усі_тести"] = S
    if all_cls:
        C = pd.concat(all_cls)
        for model in C["модель"].unique():
            Cm = C[C["модель"] == model].assign(**{"тема: порівняння": lambda x: x["тема"] + ": " + x["порівняння"]})
            mat = Cm.pivot_table(index="тема: порівняння", columns="набір ознак", values="roc_auc", sort=False)
            plot_summary_heatmap(mat, f"ROC AUC ({model}) по темах і методах",
                                 out / f"summary_classification_{model}.png", "YlGn", vmin=0.5, vmax=1,
                                 fmt=".3f", cbar="ROC AUC")
            sheets[f"AUC_{model}"] = mat.reset_index()
    if sheets:
        if RUN_FULL_EXCEL:
            save_excel(sheets, out / "summary.xlsx")
    print("\n" + "=" * 60)
    for t in done:
        print(f"  ✓ {t:<20} -> {topic_dir(base_out, t).name}")
    for t in failed:
        print(f"  ✗ {t:<20} -> помилка, див. повідомлення вище")
    print(f"  Зведення по всіх темах -> {out.name}")
    print(f"Готово. Звіти в: {base_out.resolve()}")


def make_demo(src, root="demo_results", topic="sport"):
    """Створює тестову структуру: справжні дані = human, штучно змінені = llm.
    ЛИШЕ ДЛЯ ПЕРЕВІРКИ РОБОТИ ПРОГРАМИ, не для висновків!"""
    rng = np.random.default_rng(0)
    df = read_table(Path(src))
    h = Path(root) / topic / "human"
    l = Path(root) / topic / "llm"
    h.mkdir(parents=True, exist_ok=True)
    l.mkdir(parents=True, exist_ok=True)
    df.to_excel(h / "fluct.xlsx", index=False)
    fake = df.sample(min(len(df), 300), random_state=0).copy()
    fake["filename"] = [f"llm_{i}.txt" for i in range(len(fake))]
    for c in fake.columns:
        if c in ("no", "filename", "f_min"):
            continue
        v = pd.to_numeric(fake[c], errors="coerce")
        if v.notna().all():
            shift = rng.normal(0, 0.4) * v.std()
            fake[c] = v * rng.normal(0.9, 0.05, len(v)) + shift
    fake.to_excel(l / "fluct.xlsx", index=False)
    print(f"Демо-дані створено в {root}/  Запустіть: python text_compare.py {root} --out demo_report")


def run_from_ide():
    """Запуск без терміналу (PyCharm, VS Code, IDLE) — бере параметри з блоку RUN_* вгорі."""
    import os
    import subprocess
    here = Path(__file__).resolve().parent
    root = Path(RUN_RESULTS_DIR)
    if not root.is_absolute():
        root = here / root
    if not root.is_dir() and RUN_ASK_FOLDER:
        try:
            import tkinter as tk
            from tkinter import filedialog
            tk_root = tk.Tk()
            tk_root.withdraw()
            chosen = filedialog.askdirectory(title="Оберіть папку з результатами (тема/група/метод.xlsx)",
                                             initialdir=str(here))
            tk_root.destroy()
            if chosen:
                root = Path(chosen)
        except Exception as e:
            print(f"Не вдалося відкрити вікно вибору папки: {e}")
    if not root.is_dir():
        sys.exit(f"Папку з даними не знайдено: {root}\nВкажіть правильний шлях у RUN_RESULTS_DIR.")
    out = Path(RUN_OUT_DIR)
    if not out.is_absolute():
        out = here / out
    run(root, out, RUN_REF_GROUP, RUN_TOPICS, RUN_METHODS, RUN_FEATURES,
        RUN_CLASSIFICATION, RUN_LENGTH_RANGE)
    if RUN_OPEN_REPORT:
        try:
            if sys.platform.startswith("win"):
                os.startfile(out)
            elif sys.platform == "darwin":
                subprocess.run(["open", str(out)])
            else:
                subprocess.run(["xdg-open", str(out)])
        except Exception:
            pass


if __name__ == "__main__":
    if len(sys.argv) == 1:      # запущено кнопкою Run без аргументів
        run_from_ide()
        sys.exit(0)
    ap = argparse.ArgumentParser(description="Порівняння текстів людина vs LLM за результатами аналізу")
    ap.add_argument("root", nargs="?", help="папка з результатами (тема/група/метод.xlsx)")
    ap.add_argument("--out", default="report", help="папка для звіту")
    ap.add_argument("--ref", default="human", help="назва папки групи 'людина' (за замовчуванням human)")
    ap.add_argument("--topics", nargs="*", help="аналізувати лише ці теми")
    ap.add_argument("--methods", nargs="*", help="лише ці методи (назви файлів без розширення)")
    ap.add_argument("--features", nargs="*", help="лише ці ознаки (напр. gamma_avg r_avg)")
    ap.add_argument("--no-cls", action="store_true", help="не запускати класифікацію")
    ap.add_argument("--length-range", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="брати лише тексти з довжиною в цих межах (вирівнювання довжин)")
    ap.add_argument("--demo", metavar="FILE", help="створити тестові дані з вашого файлу")
    a = ap.parse_args()
    if a.demo:
        make_demo(a.demo)
    elif a.root:
        run(a.root, a.out, a.ref, a.topics, a.methods, a.features, not a.no_cls, a.length_range)
    else:
        ap.print_help()
