import csv
import os
import re

# ---------------------------------------------------------------------------
# Вхідна директорія з тематичними папками, наприклад:
#   generated_txt/
#     History/   *.txt
#     Science/   *.txt
# Результат буде у сусідній директорії, де до назви кожної папки додано суфікс:
#   generated2/
#     History2/  *.txt
#     Science2/  *.txt
# Вхідна директорія лише читається і не змінюється.
# ---------------------------------------------------------------------------
INPUT_ROOT = "./generated_txt"
FOLDER_SUFFIX = "2"

# Лог у CSV: у кожній тематичній папці trim_log.csv + зведений trim_log_all.csv у корені.
# False — лог лише в консолі.
WRITE_CSV_LOG = False

# Розмір у байтах UTF-8 (як розмір файлу на диску). KB = 1000, якщо міряєте в десяткових КБ.
KB = 1024
MAX_BYTES = 76 * KB   # файли, більші за це, обрізаються до цього розміру
MIN_BYTES = 55 * KB   # файли, менші за це, позначаються в лозі як «замалі»

# Приводити роздільник абзаців до "\n\n", як у нарізаних книгах
NORMALIZE_PARAGRAPHS = True

# Службові фрази чату, які іноді потрапляють у текст на стиках відповідей.
# Видаляється лише абзац, що ЦІЛКОМ збігається з шаблоном (короткий службовий рядок).
REMOVE_CHAT_PREAMBLES = True
PREAMBLE_PATTERNS = [
    r"^(?:sure|certainly|of course|okay|ok)\b[^.\n]{0,120}[:.!]?$",
    r"^here(?:'s| is) (?:the )?(?:next|continuation|chapter|part)\b[^\n]{0,120}$",
    r"^(?:continuation|continued|part \d+|chapter \d+)\s*[:.]?$",
    r"^\(?to be continued\.?\)?$",
    r"^(?:let me know|would you like|shall i|do you want)\b[^\n]{0,200}\??$",
    r"^[\s*#\-—_~•◦]{1,20}$",   # роздільники * * *, ---
]
SEP = "\n\n"


def nbytes(s: str) -> int:
    return len(s.encode("utf-8"))


def split_paragraphs(text: str) -> list[str]:
    """Ділить текст на абзаци: спершу по порожніх рядках, якщо їх немає — по переносах рядка."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    paras = re.split(r"\n\s*\n", text)
    if len(paras) == 1:
        paras = text.split("\n")
    return [re.sub(r"[ \t]+", " ", p).strip() for p in paras if p.strip()]


def is_preamble(para: str) -> bool:
    p = para.strip().strip("*_").strip()
    return len(p) < 250 and any(re.match(pat, p, flags=re.IGNORECASE) for pat in PREAMBLE_PATTERNS)


def split_by_sentences(para: str) -> list[str]:
    return [s for s in re.split(r'(?<=[.!?…"”’])\s+(?=[A-Z"“‘\'(])', para) if s]


def trim_to_bytes(paragraphs: list[str], max_bytes: int) -> str:
    """Бере цілі абзаци з початку, поки вміщаються в max_bytes.
    Якщо наступний абзац не влазить цілком — добирає з нього цілі речення."""
    out, size = [], 0
    for p in paragraphs:
        add = nbytes(p) + (len(SEP) if out else 0)
        if size + add <= max_bytes:
            out.append(p)
            size += add
            continue
        # Абзац не влазить: пробуємо взяти його початок цілими реченнями
        partial, psize = [], len(SEP) if out else 0
        for s in split_by_sentences(p):
            sadd = nbytes(s) + (1 if partial else 0)
            if size + psize + sadd > max_bytes:
                break
            partial.append(s)
            psize += sadd
        if partial:
            out.append(" ".join(partial))
        break
    return SEP.join(out)


def trim_file(src: str, dst: str) -> tuple[str, int, int, int]:
    """Обробляє один файл. Повертає (статус, вихідний розмір, новий розмір, видалено службових рядків)."""
    with open(src, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    orig_size = nbytes(raw)

    paras = split_paragraphs(raw)
    removed = 0
    if REMOVE_CHAT_PREAMBLES:
        kept = [p for p in paras if not is_preamble(p)]
        removed = len(paras) - len(kept)
        paras = kept

    clean = SEP.join(paras) if NORMALIZE_PARAGRAPHS else raw.strip()

    if nbytes(clean) > MAX_BYTES:
        result = trim_to_bytes(paras, MAX_BYTES)
        status = "обрізано"
    else:
        result = clean
        status = "без змін"

    new_size = nbytes(result)
    if new_size < MIN_BYTES:
        status = "замалий"

    with open(dst, "w", encoding="utf-8") as f:
        f.write(result)

    return status, orig_size, new_size, removed


def suffixed_path(input_root: str, src_dir: str, output_root: str) -> str:
    """generated_txt/History/Sub -> generated2/History2/Sub2 (суфікс додається до кожної папки)."""
    rel = os.path.relpath(src_dir, input_root)
    if rel == ".":
        return output_root
    return os.path.join(output_root, *[p + FOLDER_SUFFIX for p in rel.split(os.sep)])


CSV_HEADER = ["topic", "file_name", "original_bytes", "new_bytes", "kept_percent",
              "removed_preamble_paragraphs", "status"]


def write_csv(path: str, rows: list[list]):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(rows)


def process_tree():
    input_root = os.path.normpath(os.path.abspath(INPUT_ROOT))
    if not os.path.isdir(input_root):
        print(f"Папка '{INPUT_ROOT}' не знайдена.")
        return
    output_root = input_root + FOLDER_SUFFIX

    work = []
    for dirpath, dirnames, filenames in os.walk(input_root):
        dirnames.sort()
        txts = sorted(f for f in filenames if f.lower().endswith(".txt"))
        if txts:
            work.append((dirpath, txts))

    if not work:
        print(f"У '{INPUT_ROOT}' та її підпапках немає .txt файлів.")
        return

    total_files = sum(len(t) for _, t in work)
    print(f"Вхід:  {input_root}")
    print(f"Вихід: {output_root}")
    print(f"Папок з текстами: {len(work)}, файлів усього: {total_files}. "
          f"Ліміт: {MAX_BYTES // KB} КБ.\n")

    all_rows = []
    summary = []

    for dirpath, txts in work:
        out_dir = suffixed_path(input_root, dirpath, output_root)
        os.makedirs(out_dir, exist_ok=True)
        topic = os.path.relpath(dirpath, input_root)
        topic = os.path.basename(input_root) if topic == "." else topic

        print("#" * 60)
        print(f"ТЕМА: {topic}  ({len(txts)} файлів)  ->  {out_dir}")
        print("#" * 60)

        stats = {"обрізано": 0, "без змін": 0, "замалий": 0, "помилка": 0}
        topic_rows = []
        for fname in txts:
            try:
                status, orig_size, new_size, removed = trim_file(
                    os.path.join(dirpath, fname), os.path.join(out_dir, fname))
            except Exception as e:
                print(f"[ помилка] {fname}: {e}")
                stats["помилка"] += 1
                continue

            stats[status] += 1
            kept_pct = 100 * new_size / orig_size if orig_size else 0
            topic_rows.append([topic, fname, orig_size, new_size, f"{kept_pct:.1f}", removed, status])
            extra = f", видалено службових рядків: {removed}" if removed else ""
            print(f"[{status:>8}] {fname}: {orig_size / KB:.1f} КБ -> {new_size / KB:.1f} КБ{extra}")

        if WRITE_CSV_LOG:
            write_csv(os.path.join(out_dir, "trim_log.csv"), topic_rows)
        all_rows.extend(topic_rows)
        summary.append((topic, len(txts), stats))
        print()

    if WRITE_CSV_LOG:
        write_csv(os.path.join(output_root, "trim_log_all.csv"), all_rows)

    print("=" * 60)
    print("Обробку завершено. Підсумок по темах:")
    print(f"{'Тема':<26}{'файлів':>8}{'обрізано':>10}{'без змін':>10}{'замалих':>9}{'помилок':>9}")
    tot = {"обрізано": 0, "без змін": 0, "замалий": 0, "помилка": 0}
    for topic, n, st in summary:
        for k in tot:
            tot[k] += st[k]
        print(f"{topic[:25]:<26}{n:>8}{st['обрізано']:>10}{st['без змін']:>10}"
              f"{st['замалий']:>9}{st['помилка']:>9}")
    print(f"{'РАЗОМ':<26}{total_files:>8}{tot['обрізано']:>10}{tot['без змін']:>10}"
          f"{tot['замалий']:>9}{tot['помилка']:>9}")
    print(f"\n(«замалі» — менше {MIN_BYTES // KB} КБ; їх збережено, але варто перевірити)")
    print("=" * 60)


if __name__ == "__main__":
    process_tree()
