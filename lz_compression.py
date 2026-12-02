"""
Оцінка інформаційної надлишковості текстів за коефіцієнтом стисливості
(алгоритм Лемпеля-Зіва, бібліотека zlib).

Папки (створюються автоматично):
    до_стиснення/      <- сюди кладете .txt файли
    після_стиснення/   <- стиснені файли та Excel-таблиця

Запуск у PyCharm: встановіть openpyxl (pip install openpyxl) і натисніть Run.
"""

import zlib
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "before_compression"
OUTPUT_DIR = BASE_DIR / "after_compression"


def main():
    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    files = sorted(INPUT_DIR.glob("*.txt"))
    if not files:
        print(f"Покладіть .txt файли в папку {INPUT_DIR.name}/ і запустіть ще раз.")
        return

    wb = Workbook()
    ws = wb.active
    ws.title = "Стисливість"
    headers = ["Файл", "Початковий розмір, байт", "Розмір після стиснення, байт", "Коефіцієнт стиснення"]
    for col, title in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=title)
        cell.font = Font(name="Arial", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", start_color="1F4E78")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for col, width in zip("ABCD", (35, 18, 18, 16)):
        ws.column_dimensions[col].width = width

    for row, path in enumerate(files, start=2):
        data = path.read_bytes()
        compressed = zlib.compress(data, 9)          # алгоритм Лемпеля-Зіва (DEFLATE), макс. рівень
        out_path = OUTPUT_DIR / (path.name + ".zlib")
        out_path.write_bytes(compressed)

        original_size = path.stat().st_size
        compressed_size = out_path.stat().st_size
        print(f"{path.name:<35} {original_size:>10,} -> {compressed_size:>10,} байт  "
              f"K = {original_size / compressed_size:.3f}")

        ws.cell(row=row, column=1, value=path.name)
        ws.cell(row=row, column=2, value=original_size).number_format = "#,##0"
        ws.cell(row=row, column=3, value=compressed_size).number_format = "#,##0"
        ws.cell(row=row, column=4, value=f"=IFERROR(B{row}/C{row},\"\")").number_format = "0.000"
        for col in range(1, 5):
            ws.cell(row=row, column=col).font = Font(name="Arial")

    ws.freeze_panes = "A2"
    wb.calculation.fullCalcOnLoad = True
    report = OUTPUT_DIR / f"compression.xlsx"
    wb.save(report)
    print(f"\nГотово! Таблиця: {report.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
