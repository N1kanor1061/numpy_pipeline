# =====================================================================
# benchmark.py — ВРЕМЯ И ПАМЯТЬ НА ДАТАСЕТАХ РАЗНОГО РАЗМЕРА
# =====================================================================
# Запуск:  python benchmark.py
#
# time.perf_counter() — точный секундомер
# tracemalloc         — встроенный модуль Python, считает, сколько памяти выделялось.
#                        NumPy сообщает ему о своих массивах, поэтому их память тоже учитывается.

import time
import tracemalloc

from pipeline import run_pipeline

SIZES = [1_000, 10_000, 100_000, 500_000]
N_FEATURES = 8


def measure(n_samples):
    """Запускает пайплайн один раз. Возвращает (секунды, пиковая память в МБ, размер данных в МБ)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    result = run_pipeline(n_samples, N_FEATURES)
    seconds = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()   # peak — максимум памяти за время работы
    tracemalloc.stop()

    data_mb = (result["X_train"].nbytes + result["X_test"].nbytes) / 1024 ** 2
    return seconds, peak / 1024 ** 2, data_mb


def main():
    # Прогрев: первый вызов NumPy тратит время и память на разовую подготовку.
    # Запускаем пайплайн один раз "вхолостую", чтобы это не исказило первый замер.
    run_pipeline(1_000, N_FEATURES)

    print(f"{'строк':>10} | {'время, с':>9} | {'пик памяти, МБ':>14} | {'данные, МБ':>10} | {'пик/данные':>10}")
    print("-" * 66)
    for n in SIZES:
        seconds, peak_mb, data_mb = measure(n)
        print(f"{n:>10,} | {seconds:>9.3f} | {peak_mb:>14.1f} | {data_mb:>10.1f} | {peak_mb / data_mb:>9.1f}x")


if __name__ == "__main__":
    main()
