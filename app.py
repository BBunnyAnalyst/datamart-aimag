"""ҮСХ-ны аймаг, нийслэлийн самбар (Streamlit).
Ажиллуулах: streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Аймгуудын ҮСХ самбар", layout="wide")

DATA = Path(__file__).parent / "data" / "processed"

INDICATORS = {
    "Ажилгүйдлийн түвшин (%)": ("unemployment_rate", 1),
    "Дундаж цалин (мянган төгрөг)": ("salary_thousand", 1),
    "Тээврийн хэрэгсэл / 1000 хүн": ("vehicles_per_1000", 0),
    "Хүн ам (хүн)": ("population", 0),
    "Тээврийн хэрэгсэл (ширхэг)": ("vehicles", 0),
    "Хүн амын өөрчлөлт (%)": ("population_growth_pct", 1),
    "Цалингийн өөрчлөлт, нэрлэсэн (%)": ("salary_growth_pct", 1),
}
NAMES_23 = {1: "Өмнөговь", 2: "Улаанбаатар", 3: "Өндөр ажилгүйдэлтэй", 4: "Бусад аймаг"}
COLORS = {1: "#d1495b", 2: "#1d5fa8", 3: "#e49a1c", 4: "#8d99a6"}


@st.cache_data
def load():
    merged = pd.read_csv(DATA / "merged.csv")
    clusters = pd.read_csv(DATA / "cluster_change.csv").set_index("aimag")
    return merged, clusters


df, cl = load()

st.title("Аймаг, нийслэлийн нийгэм-эдийн засгийн самбар")
st.caption("22 нэгж, 2012–2025 он. Өгөгдөл: ҮСХ (data.1212.mn), 2026-12-01-нд татсан.")

# ---- Сонголтууд
with st.sidebar:
    st.header("Сонголт")
    ind_name = st.selectbox("Үзүүлэлт", list(INDICATORS))
    year = st.slider("Он", 2012, 2025, 2025)
    period = st.radio("Бүлэглэлтийн үе", ["2023–2025", "2012–2014"])
    chosen = st.multiselect(
        "Чиг хандлагад харуулах аймаг",
        sorted(df["aimag"].unique()),
        default=["Улаанбаатар", "Өмнөговь", "Орхон", "Баян-Өлгий"],
    )
    exclude = st.checkbox("Корреляцаас Улаанбаатар, Өмнөговийг хасах")

col, dec = INDICATORS[ind_name]
pcol = "2023–2025" if period == "2023–2025" else "2012–2014"
df = df.copy()
df["cluster"] = df["aimag"].map(cl[pcol])


def cname(c):
    return NAMES_23[c] if pcol == "2023–2025" else f"Бүлэг {c}"


df["Бүлэг"] = df["cluster"].map(cname)
cmap = {cname(c): COLORS[c] for c in COLORS}
order = [cname(c) for c in (1, 2, 3, 4)]
now = df[df["year"] == year].sort_values(col, ascending=False)

# ---- Хураангуй
a, b, c, d = st.columns(4)
a.metric(f"Хамгийн өндөр: {now['aimag'].iloc[0]}", f"{now[col].iloc[0]:,.{dec}f}")
b.metric(f"Хамгийн бага: {now['aimag'].iloc[-1]}", f"{now[col].iloc[-1]:,.{dec}f}")
c.metric("Медиан (22 нэгж)", f"{now[col].median():,.{dec}f}")
d.metric("Хамгийн их / хамгийн бага", f"{now[col].iloc[0] / now[col].iloc[-1]:.1f} дахин")

left, right = st.columns(2)

# ---- Эрэмбэ
with left:
    st.subheader(f"{ind_name}, {year}")
    fig = px.bar(
        now.sort_values(col), x=col, y="aimag", orientation="h", color="Бүлэг",
        color_discrete_map=cmap, category_orders={"Бүлэг": order},
        labels={col: "", "aimag": ""}, height=620,
    )
    fig.update_yaxes(categoryorder="total ascending")
    fig.update_layout(legend_title_text="", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(fig, width="stretch")

with right:
    # ---- Чиг хандлага
    st.subheader("Чиг хандлага, 2012–2025")
    med = df.groupby("year")[col].median().reset_index()
    sub = df[df["aimag"].isin(chosen)]
    fig = px.line(sub, x="year", y=col, color="aimag", markers=True, labels={"year": "", col: "", "aimag": ""}, height=300)
    fig.add_scatter(x=med["year"], y=med[col], mode="lines", name="Медиан (бүх нэгж)", line=dict(dash="dash", color="#6b7885"))
    fig.add_vline(x=year, line_width=1, line_dash="dot")
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")

    # ---- Цэгэн диаграм ба корреляц
    st.subheader("Цалин ба 1000 хүнд ногдох тээврийн хэрэгсэл")
    pts = now[~now["aimag"].isin(["Улаанбаатар", "Өмнөговь"])] if exclude else now
    r = pts["salary_thousand"].corr(pts["vehicles_per_1000"])
    st.caption(f"{year} он, n = {len(pts)}. Pearson r = **{r:.2f}**" + (" (Улаанбаатар, Өмнөговьгүй)" if exclude else ""))
    fig = px.scatter(
        pts, x="salary_thousand", y="vehicles_per_1000", color="Бүлэг", hover_name="aimag",
        color_discrete_map=cmap, category_orders={"Бүлэг": order}, height=330,
        labels={"salary_thousand": "Дундаж цалин, мян.төг", "vehicles_per_1000": "Тээвэр / 1000 хүн"},
    )
    if len(pts) > 2:
        k, m0 = np.polyfit(pts["salary_thousand"], pts["vehicles_per_1000"], 1)
        xs = np.array([pts["salary_thousand"].min(), pts["salary_thousand"].max()])
        fig.add_scatter(x=xs, y=k * xs + m0, mode="lines", name="Шулуун чиглэл", line=dict(dash="dash", color="#6b7885"))
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text="", legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")

# ---- Кластерын хүснэгт
st.subheader("Кластерын онцлог")
y0, y1 = (2023, 2025) if pcol == "2023–2025" else (2012, 2014)
win = df[df["year"].between(y0, y1)]
prof = win.groupby("cluster").agg(
    **{"Нэгж": ("aimag", lambda s: ", ".join(sorted(s.unique())) if s.nunique() <= 5 else f"{s.nunique()} нэгж"),
       "Хүн ам": ("population", "mean"), "Ажилгүйдэл, %": ("unemployment_rate", "mean"),
       "Цалин, мян.төг": ("salary_thousand", "mean"), "Тээвэр/1000": ("vehicles_per_1000", "mean"),
       "Хүн амын өөрчлөлт, %": ("population_growth_pct", "mean")}
)
prof.index = [cname(i) for i in prof.index]
st.dataframe(prof.round(2), width="stretch")
st.caption(f"{y0}–{y1} оны дундаж. Кластерын дугаар хоёр үед бие даасан тул бүрэлдэхүүнээр нь харьцуул.")

st.info(
    "Анхаарах: корреляц шалтгаан-үр дагаврыг батлахгүй. Цалин нэрлэсэн дүнтэй (инфляцаар засаагүй). "
    "Кластерт 22 ажиглалт орсон бөгөөд хоёр бүлэг ганц гишүүнтэй."
)
