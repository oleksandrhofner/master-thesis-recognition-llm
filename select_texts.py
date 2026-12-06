# -*- coding: utf-8 -*-
"""
select_texts.py — відбір текстів з вирівняним розміром ДО запуску програм аналізу.

ВХІД (ваша структура):
    generated_txt2/
        Chatgpt2/   gt_Sport2/  gt_Psychology2/ ... (12 тем)
        Deepseek2/  gt_Sport2/  ...
        Gemini2/    gt_Sport2/  ...
    nt_books2/
        Sport2/  Psychology2/ ... (12 тем)

ВИХІД (та сама ієрархія, "2" в кінці назв папок замінено на "3"):
    generated_texts/
        Chatgpt3/   gt_Sport3/  ...
        Deepseek3/  ...
        Gemini3/    ...
    nt_books3/
        Sport3/  Psychology3/ ...
    selection_report.xlsx   — що відібрано (поруч зі скриптом)

Для кожної теми:
  0) природні тексти (розділи книжок) ріжуться на фрагменти розміром, близьким до середнього
     розміру згенерованих текстів (NL_SPLIT_MODE, див. налаштування): розділи однієї книжки
     склеюються по порядку і діляться по межах абзаців — так природних текстів лишається
     набагато більше, ніж якщо брати лише цілі розділи потрібного розміру;
  1) лишаються тексти розміром у SIZE_RANGE_KB (і природні, і згенеровані);
  2) з природних текстів по одному відкидається найбільший (або найменший), доки середній
     розмір природних не зрівняється із середнім розміром усіх згенерованих текстів теми
     (з точністю TOLERANCE_KB). Згенеровані тексти не відкидаються;
  3) відібрані файли КОПІЮЮТЬСЯ (оригінали в папках "...2" не змінюються).

ЗАПУСК З PYCHARM: перевірте налаштування нижче і натисніть ▶ Run.
"""

import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ============================ НАЛАШТУВАННЯ ====================================
# Шляхи можна вказати відносно папки зі скриптом або повністю, напр. r"D:\Диплом\nt_books2"
GEN_DIR = "generated_txt2"       # папка з моделями (Chatgpt2, Deepseek2, Gemini2)
NT_DIR = "books_chapters2"              # папка з природними текстами (12 тем)
OLD_SUFFIX = "2"                  # яку цифру в кінці назв папок замінити ...
NEW_SUFFIX = "3"                  # ... на яку
SIZE_RANGE_KB = (55, 80)          # діапазон розміру файлу, КБ
MATCH_MEAN_SIZE = True            # зрівняти середній розмір природних і згенерованих
TOLERANCE_KB = 0.5                # допустима різниця середніх, КБ
EXTENSIONS = {".txt"}             # які файли вважати текстами
KB = 1024                         # 1 КБ = 1024 байти (як у Провіднику Windows)
TOPICS = None                     # None = усі теми, або напр. ["sport", "psychology"]
CLEAN_OUTPUT = True               # перед копіюванням очистити папки "...3" цієї теми
                                  # (щоб не лишилось файлів з попереднього запуску)
DRY_RUN = False                   # True — лише показати результат, нічого не копіювати

# ---------- ФРАГМЕНТАЦІЯ ПРИРОДНИХ ТЕКСТІВ (щоб їх лишалось якомога більше) ----------
# Більшість розділів книжок коротші за 55 КБ або довші за 80 КБ і через це відкидаються.
# Тому природні тексти можна перерізати на фрагменти потрібного розміру:
#   "book"    — розділи однієї книжки склеюються по порядку і ріжуться на фрагменти
#               (найбільше текстів: використовується майже весь текст книжки)
#   "chapter" — ріжуться лише розділи, довші за діапазон; короткі розділи відкидаються
#   "trim"    — кожен файл = один текст; задовгі файли ОБРІЗАЮТЬСЯ (кінець відкидається по межі
#               абзацу) до потрібного розміру, а для рівності середніх обрізаються найбільші;
#               файли, коротші за нижню межу, відкидаються
#   None      — без фрагментації (файли беруться цілими, як є)
NL_SPLIT_MODE = "trim"
# Розмір фрагмента: "llm" — середній розмір згенерованих текстів теми (тоді середні збігаються
# автоматично), або число в КБ, напр. 65
NL_FRAGMENT_TARGET = "llm"
# Як визначити книжку за назвою файлу: усе до "_chNN" ("Andrea_Pirlo_-_I_Think__ch01_8571chars.txt"
# -> "Andrea_Pirlo_-_I_Think"). Файли без "_chNN" вважаються окремими книжками.
BOOK_PATTERN = r"^(.*?)_+ch\d+"
# Якщо згенеровані тексти в середньому БІЛЬШІ за природні: замість того щоб відкидати
# найменші природні тексти (втрачається більшість!), найбільші згенеровані тексти обрізаються
# (кінець по межі абзацу) до спільного рівня, доки їх середній розмір не зрівняється з NL.
# Так зберігаються ВСІ тексти в обох групах.
TRIM_GENERATED = True
MAX_FRAGMENTS_PER_BOOK = None     # None — без обмеження; число — щоб одна книжка не переважала
# ==============================================================================

HERE = Path(__file__).resolve().parent


def p(path):
    path = Path(path)
    return path if path.is_absolute() else HERE / path


def new_name(name):
    """Sport2 -> Sport3, gt_Sport2 -> gt_Sport3, Chatgpt2 -> Chatgpt3, nt_books2 -> nt_books3."""
    return re.sub(re.escape(OLD_SUFFIX) + r"$", NEW_SUFFIX, name)


def topic_key(name):
    """gt_Sport2 / Sport2 -> 'sport' (для зіставлення природних і згенерованих тем)."""
    name = re.sub(r"^gt[_\-\s]*", "", name, flags=re.I)
    name = re.sub(re.escape(OLD_SUFFIX) + r"$", "", name)
    return name.strip(" _-").lower()


def list_texts(folder):
    return sorted(f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in EXTENSIONS)


def collect():
    """{тема: [(група, папка_теми_вхід, папка_теми_вихід, файл), ...]}, {тема: назва папки NL}."""
    gen, nt = p(GEN_DIR), p(NT_DIR)
    for d in (gen, nt):
        if not d.is_dir():
            sys.exit(f"Папку не знайдено: {d}\nПеревірте GEN_DIR / NT_DIR у налаштуваннях.")
    nt_out_root = nt.parent / new_name(nt.name)
    if nt_out_root == nt:
        sys.exit(f"Назва '{nt.name}' не закінчується на '{OLD_SUFFIX}' — нікуди копіювати.")
    data, names = {}, {}
    for tdir in sorted(x for x in nt.iterdir() if x.is_dir()):
        key = topic_key(tdir.name)
        names[key] = tdir.name
        for f in list_texts(tdir):
            data.setdefault(key, []).append(("NL", tdir, nt_out_root / new_name(tdir.name), f))
    models = [x for x in sorted(gen.iterdir()) if x.is_dir() and x.name.endswith(OLD_SUFFIX)]
    if not models:
        sys.exit(f"У {gen} немає папок моделей, що закінчуються на '{OLD_SUFFIX}' (Chatgpt2, ...)")
    for mdir in models:
        model = mdir.name[: -len(OLD_SUFFIX)]
        for tdir in sorted(x for x in mdir.iterdir() if x.is_dir()):
            key = topic_key(tdir.name)
            names.setdefault(key, tdir.name)
            out_dir = gen / new_name(mdir.name) / new_name(tdir.name)
            for f in list_texts(tdir):
                data.setdefault(key, []).append((model, tdir, out_dir, f))
    return data, names


# ------------------------------- ФРАГМЕНТАЦІЯ --------------------------------
def read_text(path):
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def nbytes(text):
    return len(text.encode("utf-8"))


def chapter_num(path):
    m = re.search(r"_ch(\d+)", path.stem, flags=re.I)
    return int(m.group(1)) if m else 0


def book_of(path, tdir):
    m = re.match(BOOK_PATTERN, path.stem, flags=re.I)
    rel_parent = str(path.parent.relative_to(tdir))
    name = m.group(1) if m else path.stem
    return (rel_parent, name)


def units_of(text):
    """Абзаци/рядки; занадто довгі рядки діляться на речення."""
    out = []
    for line in text.splitlines(keepends=True):
        if nbytes(line) > 8 * KB:
            out += re.split(r"(?<=[.!?…])\s+", line)
            out = [u if u.endswith(("\n", " ")) else u + " " for u in out]
        else:
            out.append(line)
    return [u for u in out if u]


def cut(units, target_b, lo_b, hi_b):
    """Ріже послідовність абзаців [(текст, файл), ...] на фрагменти розміром близько target_b
    (у межах lo_b..hi_b). Повертає [(текст_фрагмента, [файли-джерела]), ...]."""
    frags, cur, size = [], [], 0

    def close():
        frags.append(("".join(u for u, _ in cur), list(dict.fromkeys(f for _, f in cur))))

    for u, src in units:
        ub = nbytes(u)
        if cur and size + ub > hi_b and size >= lo_b:
            close(); cur, size = [], 0
        cur.append((u, src)); size += ub
        if size >= target_b:
            close(); cur, size = [], 0
    if cur:   # залишок у кінці книжки
        rest = "".join(u for u, _ in cur)
        srcs = list(dict.fromkeys(f for _, f in cur))
        if nbytes(rest.strip()) >= lo_b:
            frags.append((rest, srcs))
        elif frags and nbytes(frags[-1][0]) + nbytes(rest) <= hi_b:
            frags[-1] = (frags[-1][0] + rest, list(dict.fromkeys(frags[-1][1] + srcs)))
    return [(t.strip() + "\n", srcs) for t, srcs in frags if t.strip()]


def fragment_nl(nl_rows, target_kb):
    """Перетворює рядки природних текстів на фрагменти. Повертає нові рядки."""
    lo_b, hi_b = (x * KB for x in SIZE_RANGE_KB) if SIZE_RANGE_KB else (0, float("inf"))
    target_b = target_kb * KB
    books = {}
    for grp, tdir, out_dir, f in nl_rows:
        key = (book_of(f, tdir) if NL_SPLIT_MODE == "book" else (str(f.parent.relative_to(tdir)), f.stem))
        books.setdefault((tdir, out_dir) + key, []).append(f)
    rows = []
    for (tdir, out_dir, rel_parent, name), files in books.items():
        files = sorted(files, key=lambda x: (chapter_num(x), x.name))
        units = []
        for f in files:
            txt = read_text(f)
            units += [(u, f.name) for u in units_of(txt if txt.endswith("\n") else txt + "\n")]
        frags = cut(units, target_b, lo_b, hi_b)
        if MAX_FRAGMENTS_PER_BOOK:
            frags = frags[:MAX_FRAGMENTS_PER_BOOK]
        safe = re.sub(r"[^\w\-.]+", "_", name)[:80]
        for k, (text, srcs) in enumerate(frags, 1):
            src = ", ".join(srcs)
            fname = str(Path(rel_parent) / f"{safe}__part{k:03d}.txt") if rel_parent != "." \
                else f"{safe}__part{k:03d}.txt"
            rows.append({"група": "NL", "вхід": tdir, "вихід": out_dir, "шлях": None, "файл": fname,
                         "розмір, КБ": nbytes(text) / KB, "текст": text, "джерело": src})
    return rows


def trim_text(text, max_b):
    """Перші абзаци тексту, що вміщаються в max_b байтів."""
    out, size = [], 0
    for u in units_of(text if text.endswith("\n") else text + "\n"):
        ub = nbytes(u)
        if out and size + ub > max_b:
            break
        out.append(u); size += ub
    return "".join(out).strip() + "\n"


def trim_nl(nl_rows):
    """Режим "trim": кожен файл — один текст; файли, довші за верхню межу, обрізаються до неї,
    коротші за нижню межу — відкидаються. (Вирівнювання середніх — далі, у match_means.)"""
    lo, hi = SIZE_RANGE_KB if SIZE_RANGE_KB else (0, float("inf"))
    rows = [r for r in as_rows(nl_rows) if r["розмір, КБ"] >= lo]
    n_short = len(nl_rows) - len(rows)
    rows, n_trim = trim_to(rows, hi)
    rows = [r for r in rows if r["розмір, КБ"] >= lo]
    print(f"  Обрізано до {hi} КБ: {n_trim} файл(ів); відкинуто як закороткі (< {lo} КБ): {n_short}")
    return rows


def trim_to(rows, cap_kb):
    """Обрізає тексти, більші за cap_kb, по межі абзацу. Повертає (нові рядки, скільки обрізано)."""
    out, n = [], 0
    for r in rows:
        if r["розмір, КБ"] > cap_kb:
            src = r["текст"] if isinstance(r["текст"], str) else read_text(r["шлях"])
            text = trim_text(src, cap_kb * KB)
            r = {**r, "текст": text, "розмір, КБ": nbytes(text) / KB,
                 "джерело": r["джерело"].replace(" (обрізано)", "") + " (обрізано)"}
            n += 1
        out.append(r)
    return out, n


def cap_trim(rows, target_kb, lo_kb):
    """Обрізає найбільші тексти до спільного рівня C так, щоб середній розмір = target_kb."""
    sizes = np.array([r["розмір, КБ"] for r in rows])
    if not len(sizes) or sizes.mean() <= target_kb:
        return rows, None, 0
    a, b = max(lo_kb, target_kb), sizes.max()
    for _ in range(60):                    # рівень C: mean(min(size, C)) = target
        c = (a + b) / 2
        if np.minimum(sizes, c).mean() > target_kb:
            b = c
        else:
            a = c
    cap = (a + b) / 2
    for _ in range(8):                     # уточнення: обрізання по абзацу дає трохи менший розмір
        new, n = trim_to(rows, cap)
        diff = target_kb - np.mean([r["розмір, КБ"] for r in new])
        if abs(diff) <= TOLERANCE_KB / 3 or n == 0:
            break
        cap += diff * len(rows) / max(n, 1)
    return new, cap, n


def diagnose(nl, target):
    """Скільки природних текстів узагалі можна отримати з наявного обсягу."""
    sizes = np.array([f.stat().st_size / KB for _, _, _, f in nl])
    if not len(sizes):
        return
    lo, hi = SIZE_RANGE_KB if SIZE_RANGE_KB else (0, float("inf"))
    print(f"  Природні файли: {len(sizes)} шт., разом {sizes.sum() / 1024:.1f} МБ, медіана {np.median(sizes):.1f} КБ")
    print(f"    коротші за {lo} КБ: {(sizes < lo).sum()},  у межах {lo}–{hi} КБ: "
          f"{((sizes >= lo) & (sizes <= hi)).sum()},  довші за {hi} КБ: {(sizes > hi).sum()}")
    print(f"    максимум текстів по ~{target:.0f} КБ з усього обсягу (режим 'book'): ≈ {int(sizes.sum() // target)};"
          f"  у режимі 'trim': ≈ {(sizes >= lo).sum()}")


def as_rows(rows):
    """Звичайні (цілі) файли -> рядки таблиці."""
    out = []
    for grp, tdir, out_dir, f in rows:
        out.append({"група": grp, "вхід": tdir, "вихід": out_dir, "шлях": f,
                    "файл": str(f.relative_to(tdir)), "розмір, КБ": f.stat().st_size / KB,
                    "текст": None, "джерело": f.name})
    return out


def select(rows):
    nl = [r for r in rows if r[0] == "NL"]
    gen = [r for r in rows if r[0] != "NL"]
    gen_rows = as_rows(gen)
    if NL_FRAGMENT_TARGET == "llm":
        sizes = [r["розмір, КБ"] for r in gen_rows
                 if not SIZE_RANGE_KB or SIZE_RANGE_KB[0] <= r["розмір, КБ"] <= SIZE_RANGE_KB[1]]
        target = float(np.mean(sizes)) if sizes else (np.mean(SIZE_RANGE_KB) if SIZE_RANGE_KB else 65)
    else:
        target = float(NL_FRAGMENT_TARGET)
    diagnose(nl, target)
    if NL_SPLIT_MODE == "trim" and nl:
        nl_rows = trim_nl(nl)
    elif NL_SPLIT_MODE in ("book", "chapter") and nl:
        print(f"  Природні тексти ріжуться на фрагменти ~{target:.1f} КБ (режим '{NL_SPLIT_MODE}')")
        nl_rows = fragment_nl(nl, target)
        print(f"  {len(nl)} файлів природних текстів -> {len(nl_rows)} фрагментів")
    else:
        nl_rows = as_rows(nl)
    lo, hi = SIZE_RANGE_KB if SIZE_RANGE_KB else (0, float("inf"))
    if NL_SPLIT_MODE == "trim" or TRIM_GENERATED:     # задовгі згенеровані теж обрізаються до межі
        gen_rows, n = trim_to(gen_rows, hi)
    if MATCH_MEAN_SIZE:
        inr = lambda rs: [r for r in rs if lo <= r["розмір, КБ"] <= hi]
        m_nl = np.mean([r["розмір, КБ"] for r in inr(nl_rows)]) if inr(nl_rows) else np.nan
        m_gen = np.mean([r["розмір, КБ"] for r in inr(gen_rows)]) if inr(gen_rows) else np.nan
        print(f"  Середній розмір до вирівнювання: природні {m_nl:.2f} КБ, згенеровані {m_gen:.2f} КБ")
        if m_gen > m_nl + TOLERANCE_KB and TRIM_GENERATED:
            keep_rows = [r for r in gen_rows if not (lo <= r["розмір, КБ"] <= hi)]
            trimmed, cap, n = cap_trim(inr(gen_rows), m_nl, lo)
            gen_rows = trimmed + keep_rows
            print(f"  Згенеровані більші -> обрізано {n} згенерованих текст(ів) до ≤ {cap:.1f} КБ")
        elif m_nl > m_gen + TOLERANCE_KB and NL_SPLIT_MODE == "trim":
            keep_rows = [r for r in nl_rows if not (lo <= r["розмір, КБ"] <= hi)]
            trimmed, cap, n = cap_trim(inr(nl_rows), m_gen, lo)
            nl_rows = trimmed + keep_rows
            print(f"  Природні більші -> обрізано {n} природних текст(ів) до ≤ {cap:.1f} КБ")
    df = pd.DataFrame(nl_rows + gen_rows)
    is_nl = df["група"] == "NL"
    keep = pd.Series(True, index=df.index)
    if SIZE_RANGE_KB:
        lo, hi = SIZE_RANGE_KB
        keep &= df["розмір, КБ"].between(lo, hi)
    removed = 0
    if MATCH_MEAN_SIZE and (keep & ~is_nl).any() and (keep & is_nl).sum() > 3:
        target = df.loc[keep & ~is_nl, "розмір, КБ"].mean()
        nl = df.loc[keep & is_nl, "розмір, КБ"].sort_values()
        while len(nl) > 3 and abs(nl.mean() - target) > TOLERANCE_KB:
            new = nl.iloc[:-1] if nl.mean() > target else nl.iloc[1:]
            if abs(new.mean() - target) >= abs(nl.mean() - target):
                break
            nl = new
            removed += 1
        keep &= ~is_nl | df.index.isin(nl.index)
        if abs(nl.mean() - target) > TOLERANCE_KB:
            print(f"  ! не вдалося зрівняти середні точніше ніж {abs(nl.mean() - target):.2f} КБ")
    df["відібрано"] = np.where(keep, "так", "ні")
    return df, removed


def summary(df, mask):
    g = df[mask].groupby("група")["розмір, КБ"]
    s = pd.DataFrame({"кількість": g.size(), "середній, КБ": g.mean().round(2),
                      "мін, КБ": g.min().round(1), "макс, КБ": g.max().round(1)})
    order = ["NL"] + sorted(i for i in s.index if i != "NL")
    return s.reindex([i for i in order if i in s.index])


def main():
    data, names = collect()
    report, overview, skipped = {}, [], []
    for key in sorted(data):
        if TOPICS and key not in [t.lower() for t in TOPICS]:
            continue
        title = names.get(key, key)
        print(f"\n########## Тема: {title} ##########")
        df, removed = select(data[key])
        groups = set(df["група"])
        if "NL" not in groups or groups == {"NL"}:
            what = "природних" if "NL" not in groups else "згенерованих"
            print(f"  ! немає {what} текстів для цієї теми (перевірте назви папок) — пропущено")
            skipped.append(title)
            continue
        sel = df["відібрано"] == "так"
        print("  Усі тексти:\n  " + summary(df, df.index == df.index).to_string().replace("\n", "\n  "))
        print(f"  Відібрано (діапазон {SIZE_RANGE_KB} КБ"
              + (f"; з природних додатково відкинуто {removed} для рівності середніх" if MATCH_MEAN_SIZE else "")
              + "):\n  " + summary(df, sel).to_string().replace("\n", "\n  "))
        nl_mean = df.loc[sel & (df["група"] == "NL"), "розмір, КБ"].mean()
        gen_mean = df.loc[sel & (df["група"] != "NL"), "розмір, КБ"].mean()
        print(f"  Середній розмір: природні {nl_mean:.2f} КБ, згенеровані (усі разом) {gen_mean:.2f} КБ")
        s = summary(df, sel)
        for g in groups:
            n = int(s.loc[g, "кількість"]) if g in s.index else 0
            if n < 10:
                print(f"  ! у групі {g} відібрано лише {n} текст(ів)")

        if not DRY_RUN:
            inputs = set(df["вхід"])
            if CLEAN_OUTPUT:
                for out_dir in set(df["вихід"]):
                    # видаляємо лише вихідні папки "...3" цієї теми, ніколи не вхідні
                    if out_dir.exists() and out_dir.name.endswith(NEW_SUFFIX) and out_dir not in inputs:
                        shutil.rmtree(out_dir)
            for _, r in df[sel].iterrows():
                dst = r["вихід"] / r["файл"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(r["текст"], str):   # фрагмент природного тексту
                    dst.write_text(r["текст"], encoding="utf-8")
                else:
                    shutil.copy2(r["шлях"], dst)
            print(f"  Скопійовано {int(sel.sum())} файлів")

        overview.append({"тема": title,
                         **{f"{g}: к-сть": int(s.loc[g, "кількість"]) if g in s.index else 0
                            for g in ["NL"] + sorted(groups - {"NL"})},
                         "середній NL, КБ": round(nl_mean, 2),
                         "середній згенерованих, КБ": round(gen_mean, 2)})
        report[f"{key[:20]} файли"] = (
            df.assign(**{"розмір, КБ": df["розмір, КБ"].round(2), "звідки": [str(x) for x in df["вхід"]]})
            [["група", "файл", "розмір, КБ", "відібрано", "джерело", "звідки"]]
            .sort_values(["група", "відібрано", "файл"], ascending=[True, False, True]))

    if overview:
        path = HERE / "selection_report.xlsx"
        with pd.ExcelWriter(path, engine="openpyxl") as w:
            pd.DataFrame(overview).to_excel(w, sheet_name="Підсумок", index=False)
            for name, d in report.items():
                d.to_excel(w, sheet_name=name[:31], index=False)
        print("\n" + "=" * 60 + "\n" + pd.DataFrame(overview).to_string(index=False))
        print(f"\nЗвіт: {path}")
    if skipped:
        print(f"! Пропущені теми (немає пари природні/згенеровані): {skipped}")
    if DRY_RUN:
        print("\nDRY_RUN = True: файли не копіювались. Перевірте результат і поставте DRY_RUN = False.")
    elif overview:
        nt = p(NT_DIR)
        print(f"\nГотово.\n  Природні:    {nt.parent / new_name(nt.name)}\n"
              f"  Згенеровані: {p(GEN_DIR)} -> папки ...{NEW_SUFFIX}")


if __name__ == "__main__":
    main()
