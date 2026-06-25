"""
test_SimpleAnalysis — модульные тесты для проекта SimpleAnalysis

Тесты проверяют корректность работы программных модулей проекта:
  1. формирование набора данных (generate_series);
  2. расчёт числовых характеристик (compute_characteristics);
  3. округление значений до сотен (round_to_hundreds);
  4. формирование DataFrame с отсортированными столбцами (build_dataframe).

Тесты  импортируют функции программы SimpleAnalysis.py и сравнивают фактический результат с ожидаемым

Запуск:  python -m pytest test_SimpleAnalysis.py -v
"""

import math

import numpy as np
import pandas as pd

import SimpleAnalysis as sa


# эталонные (ожидаемые) значения при SEED = 42, N = 1000 
EXPECTED_MIN = -9991
EXPECTED_MAX = 9968
EXPECTED_SUM = -134294
EXPECTED_REPEATING = 26
EXPECTED_STD = 5755.5492


def test_generate_series_length():
    # набор должен содержать ровно N = 1000 элементов
    series = sa.generate_series()
    assert len(series) == 1000


def test_generate_series_type_and_name():
    # результат — это pandas.Series с именем 'Значения'
    series = sa.generate_series()
    assert isinstance(series, pd.Series)
    assert series.name == "Значения"


def test_generate_series_range():
    # все значения находятся внутри диапазона [-10000; 10000]
    series = sa.generate_series()
    assert series.min() >= -10000
    assert series.max() <= 10000


def test_generate_series_reproducible():
    # фиксированный seed обеспечивает воспроизводимость набора данных
    first = sa.generate_series()
    second = sa.generate_series()
    assert first.equals(second)


def test_min():
    # минимальное значение набора = -9991
    series = sa.generate_series()
    assert sa.compute_characteristics(series)["min"] == EXPECTED_MIN


def test_max():
    # максимальное значение набора = 9968
    series = sa.generate_series()
    assert sa.compute_characteristics(series)["max"] == EXPECTED_MAX


def test_sum():
    # сумма всех элементов набора = -134294
    series = sa.generate_series()
    assert sa.compute_characteristics(series)["sum"] == EXPECTED_SUM


def test_repeating_values():
    # количество повторяющихся значений = 26
    series = sa.generate_series()
    assert sa.compute_characteristics(series)["repeating_values"] == EXPECTED_REPEATING


def test_std():
    # среднеквадратическое отклонение (деление на N) = 5755.55
    series = sa.generate_series()
    std = sa.compute_characteristics(series)["std"]
    assert math.isclose(std, EXPECTED_STD, abs_tol=1e-3)


def test_round_to_hundreds_rule():
    # округление до сотен по правилу 'доля 0.5 — от нуля'
    values = [149, 150, 151, 49, 50, -149, -150, -151, -50, 0]
    expected = [100, 200, 200, 0, 100, -100, -200, -200, -100, 0]
    result = sa.round_to_hundreds(values)
    assert list(result) == expected


def test_build_dataframe_columns():
    # DataFrame содержит три требуемых столбца
    series = sa.generate_series()
    df = sa.build_dataframe(series)
    assert list(df.columns) == ["Исходные значения", "По возрастанию", "По убыванию"]


def test_build_dataframe_sorted():
    # столбцы отсортированы по возрастанию и по убыванию корректно
    series = sa.generate_series()
    df = sa.build_dataframe(series)
    asc = df["По возрастанию"].values
    desc = df["По убыванию"].values
    assert np.all(asc[:-1] <= asc[1:])          # неубывающая последовательность
    assert np.all(desc[:-1] >= desc[1:])         # невозрастающая последовательность
    assert list(asc) == list(desc[::-1])          # столбцы зеркальны


def test_build_dataframe_length():
    # длина всех столбцов DataFrame совпадает с длиной исходного набора
    series = sa.generate_series()
    df = sa.build_dataframe(series)
    assert len(df) == len(series)
