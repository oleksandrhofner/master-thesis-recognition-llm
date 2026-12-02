from __future__ import annotations

import os
import time
import csv
import spacy
from spacy.cli import download
from langdetect import detect, LangDetectException

# Вимикаємо непотрібні важкі компоненти (parser, ner, lemmatizer),
# залишаючи тільки тегер частин мови. Це прискорює роботу у 5-8 разів.
DISABLED_COMPONENTS = ["parser", "ner", "lemmatizer"]


def load_or_download_spacy_model(model_name: str):
    """Завантажує модель spaCy, а якщо її немає у .venv — автоматично скачує."""
    try:
        model = spacy.load(model_name, exclude=DISABLED_COMPONENTS)
    except OSError:
        print(f"[!] Модель '{model_name}' не знайдена у .venv. Автоматичне завантаження...")
        download(model_name)
        model = spacy.load(model_name, exclude=DISABLED_COMPONENTS)
    model.max_length = 5_000_000
    return model


print("Завантаження моделей spaCy...")
nlp_en = load_or_download_spacy_model("en_core_web_sm")
nlp_uk = load_or_download_spacy_model("uk_core_news_sm")

# Відображення Universal Dependencies POS tags у числові коди (0..10)
POS_MAP = {
    "NOUN": 0,   # Іменник
    "PROPN": 0,  # Власна назва
    "VERB": 1,   # Дієслово
    "AUX": 1,    # Допоміжне дієслово
    "PRON": 2,   # Займенник
    "ADJ": 3,    # Прикметник
    "ADV": 4,    # Прислівник
    "ADP": 5,    # Прийменник
    "DET": 6,    # Детермінатив / Артикль
    "CONJ": 7,   # Сполучник (загальний)
    "CCONJ": 7,  # Сурядний сполучник
    "SCONJ": 7,  # Підрядний сполучник
    "NUM": 8,    # Числівник
    "PART": 9,   # Частка (to, not, 's)
    "INTJ": 10,  # Вигук
}

IGNORED_POS = {"PUNCT", "SPACE", "SYM", "X"}

INPUT_DIR = "input"
OUTPUT_DIR = "output"
LOG_FILE = "logs/unknown_tags.txt"
STATS_CSV = "logs/pos_processing_stats.csv"


def detect_language_fast(text: str) -> str:
    """Швидке визначення мови за першими 1500 символами тексту."""
    sample = text[:1500].strip()
    if not sample:
        return "en"
    try:
        lang = detect(sample)
        return "uk" if lang == "uk" else "en"
    except LangDetectException:
        return "en"


def collect_txt_files(input_folder: str) -> list[tuple[str, str]]:
    """Рекурсивно збирає всі .txt файли з папки та підпапок."""
    collected = []
    for root, _, files in os.walk(input_folder):
        rel_dir = os.path.relpath(root, input_folder)
        for f in sorted(files):
            if f.lower().endswith(".txt"):
                collected.append((rel_dir, f))
    return collected


def process_text_folder(input_folder: str, output_folder: str, global_log_file: str) -> None:
    if not os.path.exists(input_folder):
        print(f"Помилка: Вхідну папку '{input_folder}' не знайдено.")
        return

    os.makedirs(output_folder, exist_ok=True)
    if os.path.dirname(global_log_file):
        os.makedirs(os.path.dirname(global_log_file), exist_ok=True)

    file_entries = collect_txt_files(input_folder)
    if not file_entries:
        print(f"У папці '{input_folder}' не знайдено жодного .txt файлу.")
        return

    print(f"Знайдено {len(file_entries)} текстових файлів для POS-кодування.\n")

    tasks = {"en": [], "uk": []}

    for rel_dir, filename in file_entries:
        in_path = os.path.join(input_folder, filename) if rel_dir == "." else os.path.join(input_folder, rel_dir, filename)
        try:
            with open(in_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read().strip()
            if not text:
                print(f"[-] Файл порожній, пропуск: {filename}")
                continue
            lang = detect_language_fast(text)
            tasks[lang].append((text, (rel_dir, filename)))
        except Exception as e:
            print(f"[X] Помилка читання {filename}: {e}")

    unknown_logs = []
    stats_rows = []
    processed_count = 0
    start_time = time.time()

    for lang, items in tasks.items():
        if not items:
            continue

        nlp_model = nlp_uk if lang == "uk" else nlp_en
        print(f"--- Обробка пулу мови '{lang.upper()}' ({len(items)} файлів) ---")

        for doc, (rel_dir, filename) in nlp_model.pipe(items, as_tuples=True, batch_size=8):
            target_dir = output_folder if rel_dir == "." else os.path.join(output_folder, rel_dir)
            os.makedirs(target_dir, exist_ok=True)

            name_without_ext = os.path.splitext(filename)[0]
            output_path = os.path.join(target_dir, f"{name_without_ext}_output.txt")

            numbers = []
            file_unknown_tags = []

            for token in doc:
                pos_tag = token.pos_
                if token.is_space or token.is_punct or pos_tag in IGNORED_POS:
                    continue

                code = POS_MAP.get(pos_tag)
                if code is None:
                    file_unknown_tags.append(f"  - Слово '{token.text}' має невідомий тег '{pos_tag}'")
                    continue

                numbers.append(str(code))

            with open(output_path, "w", encoding="utf-8") as out_f:
                out_f.write(" ".join(numbers))

            processed_count += 1
            stats_rows.append([rel_dir, filename, lang, len(numbers), len(file_unknown_tags)])

            if file_unknown_tags:
                block = (
                    f"--- У файлі: {os.path.join(rel_dir, filename)} ---\n"
                    + "\n".join(file_unknown_tags)
                    + "\n----------------------------------------\n"
                )
                unknown_logs.append(block)
                print(f"[!] Готово (пропущено невідомих тегів: {len(file_unknown_tags)}): {filename}")
            else:
                print(f"[+] Готово ({len(numbers):,} токенів): {filename}")

    with open(STATS_CSV, "w", encoding="utf-8", newline="") as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow(["subfolder", "filename", "language", "valid_pos_tokens", "unknown_tags_count"])
        writer.writerows(stats_rows)

    elapsed = time.time() - start_time

    if not unknown_logs:
        print(f"\nЗавершено за {elapsed:.1f} сек! Оброблено {processed_count} файлів. Усі теги розпізнано ідеально.")
    else:
        with open(global_log_file, "w", encoding="utf-8") as log_f:
            log_f.writelines(unknown_logs)
        print(f"\nЗавершено за {elapsed:.1f} сек! Оброблено {processed_count} файлів.")
        print(f"Логи невідомих тегів збережено у: '{global_log_file}'")

    print(f"Статистику по кожному файлу збережено у: '{STATS_CSV}'")


if __name__ == "__main__":
    process_text_folder(INPUT_DIR, OUTPUT_DIR, LOG_FILE)