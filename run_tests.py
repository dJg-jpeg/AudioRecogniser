# run_tests.py (with evaluation)
import os

from tabulate import tabulate

from music_core import MusicRecognizerCore

# === ПАРАМЕТРИ ===
TEST_DIR = "test_variants"

# === Запуск ===
print("[INFO] Ініціалізація ядра розпізнавання...")
core = MusicRecognizerCore()

if not os.path.exists(TEST_DIR):
    print(f"[ERROR] Папка {TEST_DIR} не знайдена!")
    exit(1)

print(f"[INFO] Запуск тестів із: {TEST_DIR}")
print("=" * 60)

files = sorted(
    [f for f in os.listdir(TEST_DIR) if f.lower().endswith((".wav", ".mp3", ".flac"))]
)
if not files:
    print(f"[WARN] У папці {TEST_DIR} немає жодного аудіофайлу")
    exit(0)

results = []
raw_rows = []

for fname in files:
    path = os.path.join(TEST_DIR, fname)
    try:
        top, avg_d = core.recognize_file(path)
        if not top:
            row = [fname, "(none)", "∞", "❌"]
        else:
            best_name = top[0][0]
            dist = avg_d[best_name]
            mark = "✅" if dist < 0.35 else "⚠️"
            row = [fname, best_name, f"{dist:.2f}", mark]
        results.append(row)
        raw_rows.append(row)
    except Exception as e:
        row = [fname, "[Помилка]", "-", "❌"]
        results.append(row)
        raw_rows.append(row)

# === Вивід таблички розпізнавання ===
headers = ["Файл", "Результат", "L2-відстань", "Статус"]
print(tabulate(results, headers=headers, tablefmt="grid", stralign="left"))
