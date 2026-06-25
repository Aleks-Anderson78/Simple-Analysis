"""
SimpleAnalysis — индивидуальное задание учебной практики

Статистический анализ набора случайных целых чисел средствами Python
Используемые библиотеки: math, numpy, pandas, matplotlib

Программа последовательно:
  1) формирует набор случайных целых чисел (объект Series)
  2) рассчитывает стандартные числовые характеристики набора
  3) визуализирует исходные данные (линейный график и гистограмму)
  4) формирует DataFrame с отсортированными столбцами
  5) визуализирует отсортированные данные на одном графике
"""

import math
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SEED = 42                 # фиксируем генератор для воспроизводимости результатов
N = 1000                  # количество чисел
LOW, HIGH = -10000, 10000  # диапазон значений (включительно)
OUTPUT_DIR = "output"      # папка для сохранения графиков


def generate_series(n=N, low=LOW, high=HIGH, seed=SEED):
    # сформировать Series из n случайных целых чисел в диапазоне [low; high]
    np.random.seed(seed)
    data = np.random.randint(low, high + 1, size=n)  
    return pd.Series(data, name="Значения")


def compute_characteristics(series):
    # рассчитать стандартные числовые характеристики набора данных Series
    minimum = int(series.min())
    maximum = int(series.max())
    total = int(series.sum())

    counts = series.value_counts()
    repeating_values = int((counts > 1).sum())

    mean = series.mean()
    variance = ((series - mean) ** 2).sum() / len(series)
    std_population = math.sqrt(variance)

    return {
        "min": minimum,
        "max": maximum,
        "sum": total,
        "repeating_values": repeating_values,
        "std": std_population,
    }


def print_characteristics(series):
    # вывести числовые характеристики в консоль с пояснениями
    c = compute_characteristics(series)
    print("=== Числовые характеристики набора данных (Series) ===")
    print(f"Минимальное значение:                         {c['min']}")
    print(f"Количество повторяющихся значений (>1 раза):  {c['repeating_values']}")
    print(f"Максимальное значение:                        {c['max']}")
    print(f"Сумма чисел:                                  {c['sum']}")
    print(f"Среднеквадратическое отклонение (÷N):         {c['std']:.4f}")
    return c


def round_to_hundreds(values):
    # округлить значения до сотен по математическому правилу (0.5 — от нуля)
    arr = np.asarray(values, dtype=float)
    return (np.sign(arr) * np.floor(np.abs(arr) / 100.0 + 0.5) * 100.0).astype(int)


def plot_line(series, path):
    # построить линейный график исходного набора данных
    plt.figure(figsize=(10, 4))
    plt.plot(series.values, linewidth=0.8)
    plt.title("Линейный график исходного набора данных")
    plt.xlabel("Индекс элемента")
    plt.ylabel("Значение")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()


def plot_histogram(series, path):
    # построить прямоугольную гистограмму значений, округлённых до сотен
    rounded = round_to_hundreds(series.values)
    bins = np.arange(rounded.min() - 50, rounded.max() + 150, 100)
    plt.figure(figsize=(10, 4))
    plt.hist(rounded, bins=bins, edgecolor="black")
    plt.title("Гистограмма значений, округлённых до сотен")
    plt.xlabel("Значение (с точностью до сотен)")
    plt.ylabel("Частота")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()


def build_dataframe(series):
    # сформировать DataFrame: исходные значения и столбцы сортировки
    ascending = np.sort(series.values)
    descending = ascending[::-1]
    return pd.DataFrame({
        "Исходные значения": series.values,
        "По возрастанию": ascending,
        "По убыванию": descending,
    })


def plot_sorted(df, path):
    # построить на одном графике две линии: по возрастанию и по убыванию
    plt.figure(figsize=(10, 4))
    plt.plot(df["По возрастанию"].values, label="По возрастанию")
    plt.plot(df["По убыванию"].values, label="По убыванию")
    plt.title("Отсортированные значения: по возрастанию и по убыванию")
    plt.xlabel("Порядковый номер")
    plt.ylabel("Значение")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # получение набора данных
    series = generate_series()
    print(f"Сформирован Series из {len(series)} элементов "
          f"в диапазоне [{LOW}; {HIGH}].\n")
    print("Первые и последние элементы набора:")
    print(series.to_string(max_rows=10))
    print()

    # числовые характеристики
    print_characteristics(series)

    # 3. Визуализация исходных данных
    plot_line(series, os.path.join(OUTPUT_DIR, "line.png"))
    plot_histogram(series, os.path.join(OUTPUT_DIR, "histogram.png"))

    # формирование DataFrame 
    df = build_dataframe(series)
    print("\n=== Фрагмент сформированного DataFrame ===")
    print(df.head(10).to_string())

    # визулаизация отсортированных данных
    plot_sorted(df, os.path.join(OUTPUT_DIR, "sorted.png"))

    print("\nГотово. Графики сохранены в папку output/.")


if __name__ == "__main__":
    main()
