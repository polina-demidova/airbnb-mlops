from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Airbnb Prediction Monitoring",
    page_icon="🏠",
    layout="wide"
)

EXAMPLES_DIR = Path(__file__).parent / "examples"

BASELINE_PATH = EXAMPLES_DIR / "baseline_predictions.csv"
NEW_PATH = EXAMPLES_DIR / "new_predictions.csv"


def load_predictions(source):
    df = pd.read_csv(source)

    if "predicted_price" not in df.columns:
        raise ValueError(
            "CSV должен содержать колонку predicted_price"
        )

    values = pd.to_numeric(
        df["predicted_price"],
        errors="coerce"
    )

    values = values.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if values.empty:
        raise ValueError(
            "В файле нет корректных предсказаний"
        )

    return values


def calculate_statistics(values):
    return {
        "Количество объектов": len(values),
        "Среднее": values.mean(),
        "Медиана": values.median(),
        "Стандартное отклонение": values.std(ddof=0),
        "Минимум": values.min(),
        "25-й перцентиль": values.quantile(0.25),
        "75-й перцентиль": values.quantile(0.75),
        "95-й перцентиль": values.quantile(0.95),
        "Максимум": values.max()
    }


st.title("🏠 Airbnb — анализ предсказаний")

st.markdown(
    """
    Интерфейс анализа результатов инференса модели
    прогнозирования стоимости аренды жилья Airbnb.

    Приложение позволяет сравнивать распределения
    предсказаний базовой и новой выборок.
    """
)

st.sidebar.header("Загрузка данных")

baseline_file = st.sidebar.file_uploader(
    "Базовая выборка",
    type=["csv"],
    key="baseline"
)

new_file = st.sidebar.file_uploader(
    "Новая выборка",
    type=["csv"],
    key="new"
)

use_examples = st.sidebar.checkbox(
    "Использовать демонстрационные CSV",
    value=True
)

bins = st.sidebar.slider(
    "Количество интервалов гистограммы",
    min_value=10,
    max_value=100,
    value=40,
    step=5
)

baseline_source = baseline_file
new_source = new_file

if use_examples:
    if baseline_source is None and BASELINE_PATH.exists():
        baseline_source = BASELINE_PATH

    if new_source is None and NEW_PATH.exists():
        new_source = NEW_PATH

if baseline_source is None or new_source is None:
    st.info("Загрузите два CSV-файла для сравнения.")
    st.stop()

try:
    baseline = load_predictions(baseline_source)
    new = load_predictions(new_source)

except Exception as error:
    st.error(f"Ошибка загрузки данных: {error}")
    st.stop()


# Основные показатели

st.header("1. Основные показатели")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Объектов в базовой выборке",
    f"{len(baseline):,}"
)

col2.metric(
    "Объектов в новой выборке",
    f"{len(new):,}"
)

mean_change = new.mean() - baseline.mean()

col3.metric(
    "Среднее предсказание",
    f"{new.mean():.2f}",
    delta=f"{mean_change:+.2f}",
    delta_color="off"
)

median_change = new.median() - baseline.median()

col4.metric(
    "Медианное предсказание",
    f"{new.median():.2f}",
    delta=f"{median_change:+.2f}",
    delta_color="off"
)


# Описательная статистика

st.header("2. Сравнение статистик")

statistics = pd.DataFrame({
    "Базовая выборка": calculate_statistics(baseline),
    "Новая выборка": calculate_statistics(new)
})

statistics["Разница"] = (
    statistics["Новая выборка"]
    - statistics["Базовая выборка"]
)

st.dataframe(
    statistics.round(2),
    use_container_width=True
)


# Визуализация 1: гистограмма

st.header("3. Распределение предсказаний")

combined = pd.concat([baseline, new])

common_bins = np.histogram_bin_edges(
    combined,
    bins=bins
)

fig, ax = plt.subplots(figsize=(10, 4))

ax.hist(
    baseline,
    bins=common_bins,
    density=True,
    alpha=0.55,
    label="Базовая выборка",
    color="steelblue"
)

ax.hist(
    new,
    bins=common_bins,
    density=True,
    alpha=0.55,
    label="Новая выборка",
    color="darkorange"
)

ax.set_xlabel("Предсказанная стоимость")
ax.set_ylabel("Плотность")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.caption(
    "Гистограмма позволяет сравнить форму "
    "распределений независимо от размера выборок."
)


# Визуализация 2: boxplot

st.header("4. Сравнение медиан и разброса")

fig, ax = plt.subplots(figsize=(10, 4))

ax.boxplot(
    [baseline, new],
    showfliers=False,
    patch_artist=True,
    boxprops={"facecolor": "lightblue"}
)

ax.set_xticks([1, 2])
ax.set_xticklabels([
    "Базовая выборка",
    "Новая выборка"
])

ax.set_ylabel("Предсказанная стоимость")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.caption(
    "Boxplot показывает медианы, квартили и разброс. "
    "Выбросы скрыты только для удобства визуализации."
)


# Визуализация 3: ECDF

st.header("5. Накопленные распределения (ECDF)")

fig, ax = plt.subplots(figsize=(10, 4))

for values, label, color in [
    (baseline, "Базовая выборка", "steelblue"),
    (new, "Новая выборка", "darkorange")
]:
    sorted_values = np.sort(values)

    probabilities = (
        np.arange(1, len(sorted_values) + 1)
        / len(sorted_values)
    )

    ax.step(
        sorted_values,
        probabilities,
        where="post",
        label=label,
        color=color
    )

ax.set_xlabel("Предсказанная стоимость")
ax.set_ylabel("Накопленная доля объектов")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)


# Выводы

st.header("6. Результаты сравнения")

if baseline.mean() != 0:
    relative_change = (
        (new.mean() - baseline.mean())
        / baseline.mean()
        * 100
    )

    st.write(
        f"Изменение среднего предсказания: "
        f"{relative_change:+.2f}%."
    )

st.write(
    f"Изменение медианы: {median_change:+.2f}."
)

st.write(
    f"Стандартное отклонение базовой выборки: "
    f"{baseline.std(ddof=0):.2f}."
)

st.write(
    f"Стандартное отклонение новой выборки: "
    f"{new.std(ddof=0):.2f}."
)

st.info(
    "Различия распределений могут свидетельствовать "
    "об изменении характеристик входных данных. "
    "Однако сами по себе они не доказывают "
    "ухудшение качества модели или наличие дрейфа."
)

st.caption(
    "Демонстрационные CSV сформированы случайным "
    "разделением тестовой выборки на две части. "
    "Истинные значения целевой переменной отсутствуют, "
    "поэтому метрики качества не рассчитываются."
)