# =====================================================================
# main.py — ЗАПУСК ПАЙПЛАЙНА И ОТЧЁТ
# =====================================================================
# Запуск:  python main.py
# Настройки — в блоке НАСТРОЙКИ ниже: можно поменять и запустить снова.

import numpy as np

from pipeline import (run_pipeline, check_scaling, correlation_matrix,
                      top_correlated_pairs, iterate_batches, save_results)

# ---------------------------- НАСТРОЙКИ ----------------------------
N_SAMPLES = 1000          # строк (не меньше 1000 по заданию)
N_FEATURES = 8            # признаков (не меньше 8 по заданию)
SEED = 42                 # seed — результат одинаковый при каждом запуске
SCALING = "standard"      # "standard" или "minmax"
OUTLIER_METHOD = "clip"   # "clip" (ограничить) или "remove" (удалить строки)
BATCH_SIZE = 128
OUTPUT_DIR = "output"
# -------------------------------------------------------------------


def main():
    np.set_printoptions(precision=3, suppress=True)   # красивый вывод чисел

    result = run_pipeline(N_SAMPLES, N_FEATURES, SEED, SCALING, OUTLIER_METHOD)
    s = result["stats"]
    X_train, X_test = result["X_train"], result["X_test"]
    y_train, y_test = result["y_train"], result["y_test"]

    print("=== ПАЙПЛАЙН ПОДГОТОВКИ ДАННЫХ ===")
    print(f"Строк после добавления шума:  {s['rows_raw']} (пропусков: {s['nan_raw']})")
    print(f"Удалено дубликатов:           {s['duplicates_removed']}")
    print(f"Пропуски заполнены медианами: {s['medians']}")
    print(f"Обработано выбросов ({OUTLIER_METHOD}):    {s['outliers_handled']}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Пропусков после обработки:    {int(np.isnan(X_train).sum() + np.isnan(X_test).sum())}")

    print(f"\n=== ПРОВЕРКА МАСШТАБИРОВАНИЯ ({SCALING}) ===")
    ok, details = check_scaling(X_train, SCALING)
    print(("✔ OK: " if ok else "✘ ОШИБКА: ") + details)
    print("mean по столбцам train:", X_train.mean(axis=0))
    print("std  по столбцам train:", X_train.std(axis=0))

    print("\n=== КОРРЕЛЯЦИИ ===")
    corr = correlation_matrix(X_train)
    print(corr)
    print("Самые коррелирующие пары:")
    for i, j, r in top_correlated_pairs(corr, n=3):
        print(f"  feature_{i} и feature_{j}: r = {r:+.3f}")

    print(f"\n=== БАТЧИ (размер {BATCH_SIZE}) ===")
    sizes = [len(xb) for xb, yb in iterate_batches(X_train, y_train, BATCH_SIZE)]
    print(f"Батчей: {len(sizes)}, размеры: {sizes}")

    print("\n=== СОХРАНЕНИЕ ===")
    for path in save_results(OUTPUT_DIR, X_train, X_test, y_train, y_test, result["scaler"]):
        print("  ✔", path)


if __name__ == "__main__":
    main()
