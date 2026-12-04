# =====================================================================
# pipeline.py — ФУНКЦИИ ПАЙПЛАЙНА ПРЕДОБРАБОТКИ ДАННЫХ (только NumPy)
# =====================================================================
# Каждый этап — отдельная функция: получает массивы, возвращает массивы.
# Здесь нет print(): функции только считают. Печатает отчёт main.py.
#
# Обозначения:
#   X — матрица признаков (строки = объекты, столбцы = признаки)
#   y — целевой вектор (то, что модель будет предсказывать)

import os
import numpy as np


# ---------------------------------------------------------------------
# 1. Генерация данных
# ---------------------------------------------------------------------
def generate_data(n_samples=1000, n_features=8, seed=42):
    """Создаёт матрицу признаков X (n_samples × n_features) и целевой вектор y.

    Некоторые признаки специально делаем зависимыми друг от друга,
    чтобы матрица корреляций была интересной.
    """
    rng = np.random.default_rng(seed)       # seed -> одни и те же "случайные" числа при каждом запуске

    # Каждый признак — нормальное распределение со своим средним и разбросом
    means = rng.uniform(-50, 50, n_features)          # средние признаков
    stds = rng.uniform(1, 20, n_features)             # стандартные отклонения
    X = rng.normal(means, stds, size=(n_samples, n_features))   # broadcasting: свои mean/std для каждого столбца

    # Делаем пары зависимых признаков: признак 1 почти копирует признак 0, признак 5 противоположен признаку 3
    X[:, 1] = 0.9 * X[:, 0] + rng.normal(0, 3, n_samples)
    if n_features > 5:
        X[:, 5] = -0.7 * X[:, 3] + rng.normal(0, 5, n_samples)

    # Целевой вектор: линейная комбинация признаков + шум
    weights = rng.uniform(-2, 2, n_features)
    y = X @ weights + rng.normal(0, 1, n_samples)     # @ — матричное умножение
    return X, y


# ---------------------------------------------------------------------
# 2. "Портим" данные: пропуски, выбросы, дубликаты
# ---------------------------------------------------------------------
def add_noise(X, y, missing_rate=0.05, outlier_rate=0.01, n_duplicates=20, seed=42):
    """Добавляет пропуски (NaN), выбросы и дублирующиеся строки.

    missing_rate  — доля ячеек, которые станут NaN
    outlier_rate  — доля ячеек, которые станут выбросами
    n_duplicates  — сколько строк продублировать
    Возвращает новые X, y (исходные не меняются).
    """
    rng = np.random.default_rng(seed)
    X = X.copy()                            # copy — чтобы не испортить исходный массив

    # Выбросы: в случайных ячейках значение = среднее столбца ± 10 стандартных отклонений
    outlier_mask = rng.random(X.shape) < outlier_rate          # True в ~1% ячеек
    signs = rng.choice([-1, 1], size=X.shape)
    X = np.where(outlier_mask, X.mean(axis=0) + signs * 10 * X.std(axis=0), X)

    # Пропуски: в случайных ячейках ставим NaN
    missing_mask = rng.random(X.shape) < missing_rate          # True в ~5% ячеек
    X[missing_mask] = np.nan

    # Дубликаты: берём случайные строки и дописываем их копии в конец
    dup_idx = rng.choice(len(X), size=n_duplicates, replace=False)
    X = np.vstack([X, X[dup_idx]])
    y = np.concatenate([y, y[dup_idx]])
    return X, y


# ---------------------------------------------------------------------
# 3. Удаление дубликатов
# ---------------------------------------------------------------------
def remove_duplicates(X, y):
    """Удаляет повторяющиеся строки X (и соответствующие y), сохраняя исходный порядок.

    Возвращает X, y и количество удалённых строк.
    """
    # Хитрость: смотрим на каждую строку как на один "кусок байтов".
    # Тогда одинаковые строки (даже с NaN в одних и тех же местах) совпадут.
    X_cont = np.ascontiguousarray(X)
    rows_as_bytes = X_cont.view(np.dtype((np.void, X_cont.dtype.itemsize * X_cont.shape[1]))).ravel()

    # return_index=True — индекс ПЕРВОГО появления каждой уникальной строки
    _, first_idx = np.unique(rows_as_bytes, return_index=True)
    keep = np.sort(first_idx)               # сортируем индексы, чтобы сохранить исходный порядок строк
    return X[keep], y[keep], len(X) - len(keep)


# ---------------------------------------------------------------------
# 4. Заполнение пропусков медианами
# ---------------------------------------------------------------------
def fill_missing_with_median(X):
    """Заменяет NaN медианой своего столбца. Возвращает X и вектор медиан."""
    medians = np.nanmedian(X, axis=0)       # медиана каждого столбца без учёта NaN
    X = X.copy()
    rows, cols = np.where(np.isnan(X))      # координаты всех NaN
    X[rows, cols] = medians[cols]           # в каждую дырку — медиана ЕЁ столбца
    return X, medians


# ---------------------------------------------------------------------
# 5. Выбросы (правило IQR)
# ---------------------------------------------------------------------
def handle_outliers(X, y, method="clip", k=1.5):
    """Обрабатывает выбросы по правилу межквартильного размаха (IQR).

    Граница = [Q1 - k*IQR, Q3 + k*IQR], где IQR = Q3 - Q1, отдельно для каждого столбца.
    method="clip"   — значения за границей заменяются границей (строки остаются)
    method="remove" — строки, где есть хоть один выброс, удаляются
    Возвращает X, y и число затронутых значений (clip) или удалённых строк (remove).
    """
    q1, q3 = np.percentile(X, [25, 75], axis=0)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr          # векторы границ — по одной паре на столбец

    is_outlier = (X < lower) | (X > upper)             # broadcasting: (n, f) сравнивается с (f,)

    if method == "clip":
        return np.clip(X, lower, upper), y, int(is_outlier.sum())
    if method == "remove":
        keep = ~is_outlier.any(axis=1)                  # ~ — "не"; оставляем строки БЕЗ выбросов
        return X[keep], y[keep], int((~keep).sum())
    raise ValueError("method должен быть 'clip' или 'remove'")


# ---------------------------------------------------------------------
# 6. Перемешивание и разбиение на train / test
# ---------------------------------------------------------------------
def shuffle_and_split(X, y, test_size=0.2, seed=42):
    """Перемешивает строки и делит на train и test. Возвращает X_train, X_test, y_train, y_test."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))           # случайная перестановка номеров строк 0..n-1
    n_test = int(len(X) * test_size)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


# ---------------------------------------------------------------------
# 7. Масштабирование: standard или minmax
# ---------------------------------------------------------------------
def fit_scaler(X_train, method="standard"):
    """Считает параметры масштабирования ТОЛЬКО по train.

    method="standard" — (x - mean) / std    -> среднее 0, стандартное отклонение 1
    method="minmax"   — (x - min) / (max - min) -> значения от 0 до 1
    Возвращает словарь параметров.
    """
    if method == "standard":
        center, scale = X_train.mean(axis=0), X_train.std(axis=0)
    elif method == "minmax":
        center, scale = X_train.min(axis=0), X_train.max(axis=0) - X_train.min(axis=0)
    else:
        raise ValueError("method должен быть 'standard' или 'minmax'")
    scale = np.where(scale == 0, 1, scale)  # защита от деления на 0, если столбец постоянный
    return {"method": method, "center": center, "scale": scale}


def transform(X, params):
    """Применяет масштабирование с уже посчитанными параметрами."""
    return (X - params["center"]) / params["scale"]


def check_scaling(X_train_scaled, method="standard", tol=1e-6):
    """Проверяет результат масштабирования train. Возвращает (ok, описание)."""
    if method == "standard":
        means, stds = X_train_scaled.mean(axis=0), X_train_scaled.std(axis=0)
        ok = np.allclose(means, 0, atol=tol) and np.allclose(stds, 1, atol=tol)
        return ok, f"mean ≈ {np.abs(means).max():.2e} (макс. отклонение от 0), std от {stds.min():.4f} до {stds.max():.4f}"
    mins, maxs = X_train_scaled.min(axis=0), X_train_scaled.max(axis=0)
    ok = np.allclose(mins, 0, atol=tol) and np.allclose(maxs, 1, atol=tol)
    return ok, f"min = {mins.min():.4f}, max = {maxs.max():.4f}"


# ---------------------------------------------------------------------
# 8. Корреляции
# ---------------------------------------------------------------------
def correlation_matrix(X):
    """Матрица корреляций Пирсона между признаками (f × f)."""
    return np.corrcoef(X, rowvar=False)     # rowvar=False: признаки — это СТОЛБЦЫ


def top_correlated_pairs(corr, n=3):
    """Возвращает n пар признаков с наибольшей по модулю корреляцией: [(i, j, r), ...]."""
    i, j = np.triu_indices_from(corr, k=1)  # пары над диагональю: каждая пара один раз, без (i, i)
    values = corr[i, j]
    order = np.argsort(-np.abs(values))[:n] # сортировка по убыванию |r|
    return [(int(i[k]), int(j[k]), float(values[k])) for k in order]


# ---------------------------------------------------------------------
# 9. Батчи
# ---------------------------------------------------------------------
def iterate_batches(X, y, batch_size=64, shuffle=False, seed=None):
    """Выдаёт данные кусками (X_batch, y_batch) по batch_size строк.

    Это генератор (yield): батчи создаются по одному, а не все сразу —
    так экономится память. Последний батч может быть меньше.
    """
    idx = np.arange(len(X))
    if shuffle:
        idx = np.random.default_rng(seed).permutation(len(X))
    for start in range(0, len(X), batch_size):
        batch_idx = idx[start:start + batch_size]
        yield X[batch_idx], y[batch_idx]


# ---------------------------------------------------------------------
# 10. Сохранение
# ---------------------------------------------------------------------
def save_results(output_dir, X_train, X_test, y_train, y_test, scaler_params):
    """Сохраняет результат в .npz (всё вместе) и .csv (train и test отдельно).

    Возвращает список путей к созданным файлам.
    """
    os.makedirs(output_dir, exist_ok=True)  # создать папку, если её нет

    npz_path = os.path.join(output_dir, "dataset.npz")
    np.savez(npz_path, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
             scaler_center=scaler_params["center"], scaler_scale=scaler_params["scale"])

    paths = [npz_path]
    n_features = X_train.shape[1]
    header = ",".join([f"feature_{i}" for i in range(n_features)] + ["target"])
    for name, X_part, y_part in [("train", X_train, y_train), ("test", X_test, y_test)]:
        path = os.path.join(output_dir, f"{name}.csv")
        table = np.column_stack([X_part, y_part])   # признаки + целевой столбец справа
        np.savetxt(path, table, delimiter=",", header=header, comments="", fmt="%.6f")
        paths.append(path)
    return paths


# ---------------------------------------------------------------------
# Весь пайплайн целиком
# ---------------------------------------------------------------------
def run_pipeline(n_samples=1000, n_features=8, seed=42, scaling="standard",
                 outlier_method="clip", test_size=0.2):
    """Запускает все этапы по порядку. Возвращает словарь с результатами и статистикой."""
    X, y = generate_data(n_samples, n_features, seed)
    X, y = add_noise(X, y, seed=seed)
    stats = {"rows_raw": len(X), "nan_raw": int(np.isnan(X).sum())}

    X, y, stats["duplicates_removed"] = remove_duplicates(X, y)
    X, stats["medians"] = fill_missing_with_median(X)
    X, y, stats["outliers_handled"] = handle_outliers(X, y, method=outlier_method)

    X_train, X_test, y_train, y_test = shuffle_and_split(X, y, test_size, seed)

    # Важно: параметры масштабирования считаем ТОЛЬКО по train, а применяем и к train, и к test.
    # Если считать по всем данным, информация из test "подсмотрится" (утечка данных).
    params = fit_scaler(X_train, scaling)
    X_train, X_test = transform(X_train, params), transform(X_test, params)

    return {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
            "scaler": params, "stats": stats}
