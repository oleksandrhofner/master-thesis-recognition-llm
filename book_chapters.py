import csv
import math
import os
import re
from bs4 import BeautifulSoup
import ebooklib
from ebooklib import epub

# ---------------------------------------------------------------------------
# Вхідна директорія з тематичними папками, наприклад:
#   books_chapters/
#     History/      *.epub
#     Science/      *.epub
#     ...
# Результат буде у сусідній директорії, де до назви кожної папки додано суфікс:
#   books2/
#     History2/     *.txt + corpus_metadata.csv
#     Science2/     ...
#     corpus_metadata_all.csv   (зведені метадані по всіх темах)
# Вхідна директорія лише читається і не змінюється.
# ---------------------------------------------------------------------------
INPUT_ROOT = "./books_chapters"
FOLDER_SUFFIX = "2"

# Пропускати книги, для яких у вихідній папці вже є фрагменти (зручно для повторного запуску
# після збою). False — все обробляється заново.
SKIP_ALREADY_PROCESSED = False

# ---------------------------------------------------------------------------
# Цільовий розмір фрагмента — у БАЙТАХ UTF-8 (так само, як розмір файлу на диску).
# KB = 1024 відповідає тому, що показує провідник Windows; постав 1000, якщо міряєш у десяткових КБ.
# ---------------------------------------------------------------------------
KB = 1024
TARGET_MIN_BYTES = 55 * KB
TARGET_MAX_BYTES = 80 * KB
TARGET_MID_BYTES = (TARGET_MIN_BYTES + TARGET_MAX_BYTES) // 2

# Наскільки раніше від ідеальної точки розрізу дозволено різати по межі глави
# (краще закінчити фрагмент на кінці глави, ніж посеред сцени).
CHAPTER_BOUNDARY_SLACK = 10 * KB

# Дуже довгі абзаци ріжемо по реченнях, щоб розрізи були точнішими.
MAX_PARAGRAPH_BYTES = 8 * KB

# Мінімальна довжина глави для якісного фільтра (малі глави тепер не викидаються,
# а склеюються з сусідніми; відсікаємо лише явне сміття на кшталт титульних сторінок).
MIN_CHAPTER_CHARS = 3_000

SEP = "\n\n"
SEP_BYTES = len(SEP.encode("utf-8"))

NON_CHAPTER_TITLES = [
    r"^\s*CONTENTS\b",
    r"^\s*TABLE OF CONTENTS\b",
    r"^\s*INDEX\b",
    r"^\s*REFERENCES\b",
    r"^\s*BIBLIOGRAPHY\b",
    r"^\s*NOTES\b",
    r"^\s*ENDNOTES\b",
    r"^\s*FOOTNOTES\b",
    r"^\s*APPENDIX\b",
    r"^\s*APPENDICES\b",
    r"^\s*ACKNOWLEDGMENTS?\b",
    r"^\s*ABOUT THE AUTHOR\b",
    r"^\s*COPYRIGHT\b",
    r"^\s*DEDICATION\b",
    r"^\s*GLOSSARY\b",
    r"^\s*FURTHER READING\b",
    r"^\s*LIST OF ILLUSTRATIONS\b",
    r"^\s*LIST OF MAPS\b"
]

LEAK_PATTERNS = {
    "PDF-stream": r"^\s*stream\s*$",
    "PDF-endstream": r"^\s*endstream\s*$",
    "PDF-obj": r"\b\d+\s+\d+\s+obj\b",
    "LaTeX-cmd": r"\\[a-zA-Z]{3,}\{",
    "HTML-tag": r"<\/?(div|p|span|table|tr|td|script|style)\b"
}

CHAPTER_LINE_PATTERNS = [
    r"^\s*(?:CHAPTER|PART|BOOK|SECTION)\s+(?:[0-9]+|[IVXLCDM]+|[A-Z\-]+)(?:\s*[:.\-—]\s*.*)?$",
    r"^\s*(?:PROLOGUE|EPILOGUE|INTRODUCTION|PREFACE|FOREWORD|AFTERWORD)(?:\s*[:.\-—]\s*.*)?$",
    r"^\s*(?:[0-9]{1,3}|(?:II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV))\s*[.:\-—]?\s*$"
]

INLINE_TAGS = {"span", "a", "i", "em", "b", "strong", "small", "font", "u", "sub", "abbr", "cite", "q", "code"}


def nbytes(s: str) -> int:
    return len(s.encode("utf-8"))


# ===========================================================================
# 1. ВИТЯГУВАННЯ ГЛАВ З EPUB (логіка без змін)
# ===========================================================================

def is_service_section(title: str, first_lines: str, file_name: str) -> bool:
    check_target = f"{title}\n{first_lines}".upper()
    for pattern in NON_CHAPTER_TITLES:
        if re.search(pattern, check_target, flags=re.MULTILINE):
            return True

    lower_fn = file_name.lower()
    bad_fn_tags = ["toc", "index", "biblio", "cover", "title", "copy", "ack", "dedicat", "gloss", "footnote", "endnote"]
    if any(tag in lower_fn for tag in bad_fn_tags):
        return True

    return False


def unwrap_inline_and_dropcaps(soup: BeautifulSoup):
    for img in soup.find_all("img"):
        alt_text = img.get("alt", "").strip()
        if len(alt_text) == 1 and alt_text.isalpha():
            img.replace_with(alt_text)
        else:
            img.decompose()

    for tag in soup.find_all(list(INLINE_TAGS)):
        tag.unwrap()


def extract_clean_paragraphs_from_soup(soup: BeautifulSoup) -> list[str]:
    unwrap_inline_and_dropcaps(soup)

    paragraphs = []
    block_tags = soup.find_all(["p", "blockquote", "li"])

    if block_tags:
        for p in block_tags:
            txt = p.get_text()
            txt = re.sub(r"\s+", " ", txt).strip()
            txt = re.sub(r"\s+([,.;:!?])", r"\1", txt)
            if txt:
                paragraphs.append(txt)
    else:
        raw_text = soup.get_text(separator="\n")
        for line in raw_text.splitlines():
            txt = re.sub(r"\s+", " ", line).strip()
            txt = re.sub(r"\s+([,.;:!?])", r"\1", txt)
            if txt:
                paragraphs.append(txt)

    return paragraphs


def merge_broken_paragraphs(paragraphs: list[str]) -> list[str]:
    if not paragraphs:
        return []

    merged = []
    i = 0
    while i < len(paragraphs):
        curr = paragraphs[i]

        if len(curr) == 1 and curr.isalpha() and curr.isupper() and (i + 1) < len(paragraphs):
            nxt = paragraphs[i + 1]
            if nxt and nxt[0].islower():
                paragraphs[i + 1] = curr + nxt
                i += 1
                continue

        if not merged and re.match(r"^t\s+(?:was|is|had|would|could|should|seemed|appeared|took)\b", curr):
            curr = "I" + curr

        if merged:
            prev = merged[-1]
            prev_incomplete = not prev.endswith((".", "!", "?", '"', "”", "'", "’", ":", ";"))
            curr_continues = curr[0].islower() or curr[0] in ",.;:!?)—-"

            if prev_incomplete or curr_continues:
                sep = "" if curr[0] in ",.;:!?)" else " "
                merged[-1] = prev + sep + curr
                i += 1
                continue

        merged.append(curr)
        i += 1

    return merged


def strip_chapter_headers(paragraphs: list[str], detected_title: str = "") -> str:
    if not paragraphs:
        return ""

    paragraphs = merge_broken_paragraphs(paragraphs)

    cleaned = []
    skip_mode = True

    for idx, para in enumerate(paragraphs):
        if skip_mode and idx < 4:
            if detected_title and para.lower() == detected_title.lower():
                continue
            if any(re.match(pat, para, flags=re.IGNORECASE) for pat in CHAPTER_LINE_PATTERNS):
                continue
            if len(para) < 80 and not para.endswith((".", "!", "?", '"', "”", "'", "’")):
                continue
            skip_mode = False

        if len(cleaned) == 0:
            para = re.sub(
                r"^\s*(?:CHAPTER|PART|SECTION)\s+(?:[0-9]+|[IVXLCDM]+|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|ELEVEN|TWELVE)\b[\s:.\-—]*",
                "",
                para,
                flags=re.IGNORECASE
            ).strip()
            if re.match(r"^t\s+(?:was|is|had|would|could|should|seemed|appeared|took)\b", para):
                para = "I" + para

        if re.match(r"^[\s*#\-—_~•◦]{1,20}$", para):
            continue

        if para:
            cleaned.append(para)

    return SEP.join(cleaned).strip()


def extract_chapters_from_epub(epub_path: str) -> list[dict]:
    try:
        book = epub.read_epub(epub_path)
    except Exception as e:
        print(f"   [X] Помилка відкриття EPUB: {e}")
        return []

    raw_chapters = []

    for item_id, _ in book.spine:
        item = book.get_item_with_id(item_id)
        if not item or item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue

        soup = BeautifulSoup(item.get_content(), "html.parser")

        heading_tag = soup.find(["h1", "h2", "h3"])
        heading_text = heading_tag.get_text(separator=" ", strip=True) if heading_tag else ""

        for tag in soup(["script", "style", "table", "sup", "nav", "header", "footer", "h1", "h2", "h3", "h4", "h5", "h6"]):
            tag.decompose()

        paragraphs = extract_clean_paragraphs_from_soup(soup)
        if not paragraphs:
            continue

        first_lines = "\n".join(paragraphs[:5])
        item_name = item.get_name()

        if len(raw_chapters) > 3 and is_service_section(heading_text, first_lines, item_name):
            if any(re.search(p, f"{heading_text}\n{first_lines}".upper()) for p in [r"\bINDEX\b", r"\bBIBLIOGRAPHY\b", r"\bREFERENCES\b", r"\bNOTES\b", r"\bENDNOTES\b"]):
                print(f"   [!] Досягнуто кінцевих приміток/бібліографії ({item_name}), збір глав завершено.")
                break
            continue

        if is_service_section(heading_text, first_lines, item_name):
            continue

        clean_narrative = strip_chapter_headers(paragraphs, heading_text)
        if not clean_narrative:
            continue

        is_split_continuation = (
            not heading_text
            and raw_chapters
            and ("split" in item_name.lower() or len(clean_narrative) < 4000)
        )

        if is_split_continuation:
            combined_paras = (raw_chapters[-1]["text"] + SEP + clean_narrative).split(SEP)
            raw_chapters[-1]["text"] = SEP.join(merge_broken_paragraphs(combined_paras))
        else:
            raw_chapters.append({
                "title": heading_text if heading_text else f"Chapter_{len(raw_chapters) + 1}",
                "text": clean_narrative,
                "internal_file": item_name
            })

    return raw_chapters


# ===========================================================================
# 2. ПЕРЕВІРКА ЯКОСТІ
# ===========================================================================

def validate_quality(text: str) -> tuple[bool, str]:
    """Перевірки якості тексту без обмежень на довжину."""
    char_len = len(text)
    if char_len == 0:
        return False, "Порожній текст"

    letters = re.findall(r"[a-zA-Z]", text)
    alpha_ratio = (len(letters) / char_len) * 100
    if alpha_ratio < 75.0:
        return False, f"Низька частка літер ({alpha_ratio:.1f}%)"

    words = re.findall(r"\b[a-zA-Z]{2,}\b", text)
    if not words:
        return False, "Не знайдено слів"

    avg_word_len = sum(len(w) for w in words) / len(words)
    if not (4.0 <= avg_word_len <= 7.0):
        return False, f"Аномальна середня довжина слова ({avg_word_len:.2f})"

    for label, pattern in LEAK_PATTERNS.items():
        if re.search(pattern, text, flags=re.MULTILINE | re.IGNORECASE):
            return False, f"Виявлено розмітку ({label})"

    return True, "OK"


def validate_chapter(text: str) -> tuple[bool, str]:
    """Глава має бути не надто короткою (сміття) і якісною. Верхньої межі немає — великі глави ріжемо."""
    if len(text) < MIN_CHAPTER_CHARS:
        return False, f"Занадто коротка ({len(text):,} симв.)"
    return validate_quality(text)


# ===========================================================================
# 3. ПЕРЕНАРІЗКА КНИГИ НА ФРАГМЕНТИ 55–80 КБ
# ===========================================================================

def split_long_paragraph(paragraph: str, max_bytes: int) -> list[str]:
    """Розбиває надто довгий абзац по межах речень (а в крайньому разі — по пробілах)."""
    if nbytes(paragraph) <= max_bytes:
        return [paragraph]

    sentences = re.split(r'(?<=[.!?…"”’])\s+(?=[A-Z"“‘\'(])', paragraph)
    pieces, cur = [], ""
    for s in sentences:
        cand = s if not cur else f"{cur} {s}"
        if cur and nbytes(cand) > max_bytes:
            pieces.append(cur)
            cur = s
        else:
            cur = cand
    if cur:
        pieces.append(cur)

    # Аварійний випадок: одне «речення» довше за ліміт
    result = []
    for pc in pieces:
        while nbytes(pc) > max_bytes:
            cut = pc.rfind(" ", 0, max_bytes)
            if cut <= 0:
                cut = max_bytes
            result.append(pc[:cut].rstrip())
            pc = pc[cut:].lstrip()
        if pc:
            result.append(pc)
    return result


def build_units(chapters: list[dict]) -> list[dict]:
    """Перетворює список глав на єдиний потік абзаців з позначками початку глав."""
    units = []
    for ch_idx, ch in enumerate(chapters):
        first = True
        for para in ch["text"].split(SEP):
            para = para.strip()
            if not para:
                continue
            for piece in split_long_paragraph(para, MAX_PARAGRAPH_BYTES):
                units.append({
                    "text": piece,
                    "bytes": nbytes(piece),
                    "chapter": ch_idx,
                    "chapter_start": first,
                })
                first = False
    return units


def span_bytes(units: list[dict], start: int) -> int:
    """Розмір тексту units[start:], склеєного через SEP."""
    rest = units[start:]
    if not rest:
        return 0
    return sum(u["bytes"] for u in rest) + SEP_BYTES * (len(rest) - 1)


def choose_num_chunks(total: int) -> tuple[int, bool]:
    """
    Підбирає кількість фрагментів n так, щоб total/n потрапляло в [MIN, MAX]
    і було якомога ближче до середини діапазону.
    Повертає (n, feasible). Якщо рівно поділити неможливо (напр. книга 90 КБ:
    1 фрагмент > 80, 2 фрагменти < 55), feasible=False і хвіст книги буде відкинуто.
    """
    if total < TARGET_MIN_BYTES:
        return 0, False

    n_lo = max(1, math.ceil(total / TARGET_MAX_BYTES))
    n_hi = total // TARGET_MIN_BYTES

    if n_lo <= n_hi:
        n = round(total / TARGET_MID_BYTES)
        return min(max(n, n_lo), n_hi), True

    return max(1, n_hi), False


def chunk_book(units: list[dict]) -> tuple[list[list[dict]], int]:
    """
    Ділить потік абзаців книги на n збалансованих фрагментів.
    Ріже лише по межах абзаців; якщо поблизу ідеальної точки є межа глави — ріже по ній.
    Повертає (фрагменти, кількість відкинутих байтів).
    """
    total = span_bytes(units, 0)
    n, feasible = choose_num_chunks(total)
    if n == 0:
        return [], total

    chunks = []
    i = 0
    for k in range(n):
        if i >= len(units):
            break

        chunks_left = n - k
        remaining = span_bytes(units, i)
        is_last = (k == n - 1)

        # Ідеальний розмір цього фрагмента — рівна частка залишку
        target = remaining / chunks_left
        if not feasible:
            target = min(target, TARGET_MID_BYTES)

        cur, cur_b = [], 0
        while i < len(units):
            u = units[i]
            add = u["bytes"] + (SEP_BYTES if cur else 0)

            if cur:
                # Жорсткий ліміт (для останнього фрагмента — запобіжник: решта відкидається)
                if cur_b + add > TARGET_MAX_BYTES:
                    break
                if not is_last:
                    # Чи вміститься залишок у наступні фрагменти, якщо різати тут
                    rest_after_cut = remaining - cur_b - SEP_BYTES
                    rest_fits = rest_after_cut <= (chunks_left - 1) * TARGET_MAX_BYTES
                    # 1) Межа глави недалеко від цілі — ріжемо по ній
                    if (u["chapter_start"] and rest_fits and cur_b >= TARGET_MIN_BYTES
                            and cur_b >= target - CHAPTER_BOUNDARY_SLACK):
                        break
                    # 2) Перетнули ціль — ріжемо з того боку, що ближче до неї
                    if cur_b + add > target and cur_b >= TARGET_MIN_BYTES and rest_fits:
                        if (target - cur_b) <= (cur_b + add - target):
                            break

            cur.append(u)
            cur_b += add
            i += 1

        chunks.append(cur)

    dropped = span_bytes(units, i) if i < len(units) else 0
    return chunks, dropped


# ===========================================================================
# 4. ОБРОБКА ОДНІЄЇ КНИГИ
# ===========================================================================

def make_slug(fname: str, used: set[str]) -> str:
    """Коротка назва для файлів; якщо дві книги в одній папці дають однаковий slug — додаємо номер."""
    base = re.sub(r"[^a-zA-Z0-9_\-]", "_", os.path.splitext(fname)[0])[:35] or "book"
    slug, n = base, 2
    while slug in used:
        slug = f"{base}_{n}"
        n += 1
    used.add(slug)
    return slug


def process_book(fpath: str, out_dir: str, slug: str, topic: str) -> list[list]:
    """Нарізає одну книгу на фрагменти й зберігає їх у out_dir. Повертає рядки для CSV."""
    fname = os.path.basename(fpath)
    rows = []

    chapters = extract_chapters_from_epub(fpath)
    if not chapters:
        print("   [-] Не вдалося витягнути глави, пропуск.")
        return rows

    good_chapters = []
    for ch in chapters:
        ok, reason = validate_chapter(ch["text"].strip())
        if ok:
            good_chapters.append(ch)
        else:
            print(f"   [-] Пропущено розділ '{ch['title'][:30]}': {reason}")

    if not good_chapters:
        print("   [-] Немає якісних глав, пропуск.")
        return rows

    units = build_units(good_chapters)
    chunks, dropped = chunk_book(units)

    if not chunks:
        print(f"   [-] Книга замала ({dropped / KB:.1f} КБ < {TARGET_MIN_BYTES // KB} КБ), пропуск.")
        return rows
    if dropped:
        print(f"   [!] Розмір книги не ділиться рівно на діапазон, відкинуто хвіст {dropped / KB:.1f} КБ.")

    saved = 0
    for chunk in chunks:
        text = SEP.join(u["text"] for u in chunk).strip()
        size = nbytes(text)

        if not (TARGET_MIN_BYTES <= size <= TARGET_MAX_BYTES):
            print(f"   [-] Фрагмент поза діапазоном ({size / KB:.1f} КБ), пропуск.")
            continue

        ok, reason = validate_quality(text)
        if not ok:
            print(f"   [-] Фрагмент не пройшов перевірку якості: {reason}")
            continue

        saved += 1
        src_chapters = sorted({u["chapter"] for u in chunk})
        src_titles = " | ".join(good_chapters[c]["title"] for c in src_chapters)

        out_name = f"{slug}_part{saved:02d}_{size // KB}kb.txt"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as out_f:
            out_f.write(text)

        rows.append([
            topic, out_name, fname, saved, size, len(text),
            len(src_chapters), int(chunk[0]["chapter_start"]), src_titles
        ])
        print(f"   [+] Фрагмент {saved:02d}: {size / KB:.1f} КБ, глав всередині: {len(src_chapters)} -> {out_name}")

    print(f"   Підсумок по книзі: збережено {saved} фрагментів.")
    return rows


# ===========================================================================
# 5. ОБХІД ДИРЕКТОРІЇ З ТЕМАМИ
# ===========================================================================

CSV_HEADER = [
    "topic", "file_name", "original_book", "part_number", "byte_size", "char_count",
    "n_source_chapters", "starts_at_chapter_boundary", "source_chapter_titles"
]


def suffixed_path(input_root: str, src_dir: str, output_root: str) -> str:
    """books_chapters/History/Sub -> books2/History2/Sub2 (суфікс додається до кожної папки)."""
    rel = os.path.relpath(src_dir, input_root)
    if rel == ".":
        return output_root
    parts = [p + FOLDER_SUFFIX for p in rel.split(os.sep)]
    return os.path.join(output_root, *parts)


def write_csv(path: str, rows: list[list]):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)


def process_tree():
    input_root = os.path.normpath(os.path.abspath(INPUT_ROOT))
    if not os.path.isdir(input_root):
        print(f"Папка '{INPUT_ROOT}' не знайдена.")
        return
    output_root = input_root + FOLDER_SUFFIX

    # Збираємо папки, де є .epub (тематичні папки, а також вкладені, якщо вони є)
    work = []
    for dirpath, dirnames, filenames in os.walk(input_root):
        dirnames.sort()
        epubs = sorted(f for f in filenames if f.lower().endswith(".epub"))
        if epubs:
            work.append((dirpath, epubs))

    if not work:
        print(f"У '{INPUT_ROOT}' та її підпапках не знайдено .epub файлів.")
        return

    total_books = sum(len(e) for _, e in work)
    print(f"Вхід:  {input_root}")
    print(f"Вихід: {output_root}")
    print(f"Папок з книгами: {len(work)}, книг усього: {total_books}. "
          f"Цільовий розмір фрагмента: {TARGET_MIN_BYTES // KB}–{TARGET_MAX_BYTES // KB} КБ.\n")

    all_rows = []
    summary = []
    book_counter = 0

    for dirpath, epubs in work:
        out_dir = suffixed_path(input_root, dirpath, output_root)
        os.makedirs(out_dir, exist_ok=True)
        topic = os.path.relpath(dirpath, input_root)
        topic = os.path.basename(input_root) if topic == "." else topic

        print("#" * 60)
        print(f"ТЕМА: {topic}  ({len(epubs)} книг)  ->  {out_dir}")
        print("#" * 60)

        topic_rows = []
        used_slugs = set()
        for fname in epubs:
            book_counter += 1
            slug = make_slug(fname, used_slugs)
            print(f"[{book_counter}/{total_books}] {topic} / {fname}")

            if SKIP_ALREADY_PROCESSED and any(
                f.startswith(slug + "_part") for f in os.listdir(out_dir)
            ):
                print("   [=] Вже оброблено раніше, пропуск.\n")
                continue

            try:
                rows = process_book(os.path.join(dirpath, fname), out_dir, slug, topic)
            except Exception as e:
                # Одна зламана книга не зупиняє обробку всієї директорії
                print(f"   [X] Неочікувана помилка: {e}")
                rows = []
            topic_rows.extend(rows)
            print()

        write_csv(os.path.join(out_dir, "corpus_metadata.csv"), topic_rows)
        all_rows.extend(topic_rows)
        summary.append((topic, len(epubs), len({r[2] for r in topic_rows}), len(topic_rows)))

    os.makedirs(output_root, exist_ok=True)
    all_csv = os.path.join(output_root, "corpus_metadata_all.csv")
    write_csv(all_csv, all_rows)

    print("=" * 60)
    print("Обробку завершено. Підсумок по темах:")
    print(f"{'Тема':<30}{'книг':>8}{'з фрагм.':>10}{'фрагментів':>12}")
    for topic, n_books, n_ok, n_chunks in summary:
        print(f"{topic[:29]:<30}{n_books:>8}{n_ok:>10}{n_chunks:>12}")
    print(f"{'РАЗОМ':<30}{total_books:>8}{sum(s[2] for s in summary):>10}{len(all_rows):>12}")
    print(f"\nЗведені метадані: {all_csv}")
    print("=" * 60)


if __name__ == "__main__":
    process_tree()
