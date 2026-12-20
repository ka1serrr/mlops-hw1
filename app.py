from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

EXAMPLES = Path(__file__).parent / "examples"
PERCENTILES = [10, 25, 50, 75, 90]


def read_predictions(source):
    frame = pd.read_csv(source)
    if "prediction" not in frame:
        raise ValueError("Добавьте столбец prediction.")

    values = pd.to_numeric(frame["prediction"], errors="coerce")
    if values.empty or not np.isfinite(values).all():
        raise ValueError("Столбец prediction должен содержать числа без пропусков.")

    return values.astype(float)


def upload(label, example, description):
    file = st.file_uploader(f"{label} выборка", type="csv")

    if file is None:
        st.caption(f"Пример · {description}")
        file = EXAMPLES / example

    try:
        return read_predictions(file)
    except pd.errors.EmptyDataError:
        st.error("Файл пуст.")
    except (UnicodeDecodeError, pd.errors.ParserError):
        st.error("Проверьте кодировку UTF-8 и разделитель полей в CSV.")
    except ValueError as error:
        st.error(str(error))


def main():
    st.set_page_config(page_title="Прогнозы цен", layout="wide")
    st.title("Сравнение прогнозов цен")
    st.write("Загрузите CSV со столбцом `prediction` или сравните два примера из контрольной выборки.")

    left, right = st.columns(2)

    with left:
        baseline = upload("Базовая", "baseline.csv", "до двух гостей")

    with right:
        current = upload("Новая", "current.csv", "от трёх гостей")

    if baseline is None or current is None:
        return

    samples = {"Базовая": baseline, "Новая": current}

    summary = pd.DataFrame([
        {
            "Выборка": label,
            "Объектов": len(values),
            "Среднее": values.mean(),
            "Медиана": values.median(),
            "90-й процентиль": values.quantile(0.9),
            "Ниже нуля, %": 100 * (values < 0).mean(),
        }
        for label, values in samples.items()
    ])

    st.dataframe(summary.round(2), hide_index=True, width="stretch")

    st.subheader("Распределение цен")
    st.caption("У обеих выборок общие интервалы. Доли посчитаны от числа объектов в каждой выборке.")

    edges = np.histogram_bin_edges(pd.concat(samples.values()), bins=20)
    bins = []

    for label, values in samples.items():
        counts, _ = np.histogram(values, bins=edges)

        for low, high, count in zip(edges[:-1], edges[1:], counts):
            bins.append({"Выборка": label, "От": low, "До": high, "Доля": count / len(values)})

    colors = alt.Color("Выборка:N", scale=alt.Scale(domain=list(samples), range=["#006f70", "#bf5326"]))

    histogram = alt.Chart(pd.DataFrame(bins)).mark_bar(opacity=0.55).encode(
        x=alt.X("От:Q", bin="binned", title="Прогноз цены"),
        x2="До:Q",
        y=alt.Y("Доля:Q", stack=None, axis=alt.Axis(format=".0%")),
        color=colors,
        tooltip=[
            "Выборка:N",
            alt.Tooltip("От:Q", format=".2f"),
            alt.Tooltip("До:Q", format=".2f"),
            alt.Tooltip("Доля:Q", format=".1%"),
        ],
    )

    st.altair_chart(histogram, width="stretch")

    st.subheader("Цены по процентилям")
    st.caption("Например, у половины объявлений прогноз не превышает значения на 50-м процентиле.")

    quantiles = pd.DataFrame([
        {"Выборка": label, "Процентиль": q, "Цена": values.quantile(q / 100)}
        for label, values in samples.items()
        for q in PERCENTILES
    ])

    curve = alt.Chart(quantiles).mark_line(point=True).encode(
        x=alt.X("Процентиль:Q", axis=alt.Axis(values=PERCENTILES)),
        y=alt.Y("Цена:Q", title="Прогноз цены"),
        color=colors,
        tooltip=["Выборка:N", "Процентиль:Q", alt.Tooltip("Цена:Q", format=".2f")],
    )

    st.altair_chart(curve, width="stretch")


if __name__ == "__main__":
    main()
