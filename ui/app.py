import os
import sys
import joblib
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ml.features import CARRIER_NAMES, CATEGORICAL_COLS, NUMERIC_COLS, engineer_features

st.set_page_config(
    page_title="SkyGuard AI — Прогнозування затримок авіарейсів",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

API_URL = os.getenv("API_URL", "http://flask-api:5000")
MODEL_PATH = os.getenv("MODEL_PATH", "/app/models/flight_delay_model.joblib")

EXTENDED_CARRIERS = {
    **CARRIER_NAMES,
    "9E": "Endeavor Air",
    "OH": "PSA Airlines",
    "MQ": "Envoy Air",
    "YV": "Mesa Airlines",
    "EV": "ExpressJet",
    "HA": "Hawaiian Airlines",
    "G4": "Allegiant Air",
}

st.markdown("""
<style>
    /* Загальний світлий пастельний фон та темний читабельний шрифт */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #F4F7F9 !important;
        color: #1E293B !important;
    }
    [data-testid="stToolbar"] {
        color: #475569 !important;
    }
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1220px !important;
    }

    /* Усі заголовки та підписи полів */
    h1, h2, h3, h4, p, label, .stMarkdown, [data-testid="stWidgetLabel"] p {
        color: #1E293B !important;
    }
    [data-testid="stWidgetLabel"] p {
        font-weight: 600 !important;
        font-size: 0.92rem !important;
    }

    /* Вкладки (Tabs) */
    button[data-baseweb="tab"] {
        background-color: transparent !important;
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        border-bottom: 2px solid transparent !important;
        padding: 10px 16px !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #2B5B6C !important;
        border-bottom: 3px solid #4A7C8E !important;
    }

    /* Поля вводу та випадаючі списки (Selectbox & NumberInput) */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    input[type="number"] {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] svg {
        color: #1E293B !important;
        fill: #1E293B !important;
    }
    /* Випадаюче меню списку */
    ul[role="listbox"], ul[role="listbox"] li {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
    }
    ul[role="listbox"] li:hover {
        background-color: #E6F0F4 !important;
    }
    /* Кнопки +/- у числовому полі */
    button[data-testid="stNumberInputStepDown"],
    button[data-testid="stNumberInputStepUp"] {
        background-color: #EBF1F5 !important;
        color: #1E293B !important;
        border-color: #CBD5E1 !important;
    }

    /* Головна кнопка розрахунку (пастельний глибокий морський відтінок) */
    button[kind="primary"], div.stButton > button {
        background-color: #4A7C8E !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 1.4rem !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 6px rgba(74, 124, 142, 0.22) !important;
        transition: all 0.2s ease;
    }
    button[kind="primary"]:hover, div.stButton > button:hover {
        background-color: #3B6675 !important;
        color: #FFFFFF !important;
    }
    button[kind="primary"] p, div.stButton > button p {
        color: #FFFFFF !important;
    }

    /* Верхній банер */
    .hero-box {
        background: linear-gradient(135deg, #E2EEF4 0%, #F3ECE2 100%);
        border: 1px solid #C8DAE4;
        border-radius: 16px;
        padding: 22px 28px;
        margin-bottom: 18px;
    }
    .hero-title {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #1B3B48 !important;
    }
    .hero-sub {
        margin: 8px 0 0 0;
        font-size: 0.95rem;
        color: #334155 !important;
    }

    /* Контейнер форми та картки метрик */
    .panel-box {
        background-color: #FFFFFF;
        border: 1px solid #DCE5EC;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 14px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #D5E2EA;
        border-radius: 14px;
        padding: 18px 22px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .metric-title {
        font-size: 0.78rem;
        font-weight: 700;
        color: #64748B !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-val {
        font-size: 1.85rem;
        font-weight: 700;
        color: #1B3B48 !important;
        margin: 6px 0;
    }
    .metric-sub {
        font-size: 0.88rem;
        color: #475569 !important;
    }
</style>
""", unsafe_allow_html=True)

DAY_MAP = {
    1: "1 — Понеділок",
    2: "2 — Вівторок",
    3: "3 — Середа",
    4: "4 — Четвер",
    5: "5 — П'ятниця",
    6: "6 — Субота",
    7: "7 — Неділя",
}

try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    stats = requests.get(f"{API_URL}/stats/summary", timeout=3).json()
except Exception:
    health = {"flask": False, "redis": False, "mongodb": False, "model": "Недоступно"}
    stats = {}

st.markdown(f"""
<div class="hero-box">
    <div class="hero-title">✈️ SkyGuard AI — Аналітика авіаперевезень та прогноз затримок рейсів</div>
    <div class="hero-sub">
        Мікросервісна система машинного навчання • Вибірка: <b>{stats.get('total_flights', 25000):,} рейсів</b> •
        Базова частка затримок (&gt;15 хв): <b>{stats.get('base_delay_rate_pct', 17.46)}%</b> •
        Активна модель: <b>{stats.get('best_model', 'Gradient Boosting (HistGB)')} (ROC-AUC: {stats.get('best_test_auc', 0.6761)})</b>
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "🛫 Калькулятор рейсу та CSV-аудит",
    "📊 Аналітика та маршрути",
    "🧠 Валідація моделей ML",
    "⚙️ Системний моніторинг та кеш"
])

# === TAB 1 ===
with tab1:
    st.subheader("Параметри запланованого авіарейсу")
    carriers = stats.get("carriers", ["AA", "DL", "UA", "WN", "B6", "AS", "NK", "F9"])
    origins = stats.get("top_origins", ["ATL", "ORD", "DFW", "DEN", "LAX", "JFK", "SFO", "LAS"])
    dests = stats.get("top_dests", ["ORD", "ATL", "DFW", "LAX", "DEN", "JFK", "SFO", "SEA"])
    time_blocks = stats.get("time_blocks", ["0600-0659", "0800-0859", "1200-1259", "1600-1659", "1900-1959", "2100-2159"])

    c1, c2, c3 = st.columns(3)
    with c1:
        carrier = st.selectbox(
            "Авіакомпанія (Carrier)",
            carriers,
            format_func=lambda c: f"{c} — {EXTENDED_CARRIERS.get(c, 'Регіональні авіалінії США')}"
        )
        day_of_week = st.selectbox("День тижня вильоту", list(DAY_MAP.keys()), index=4, format_func=lambda d: DAY_MAP[d])
    with c2:
        origin = st.selectbox("Аеропорт вильоту (Origin)", origins, index=0)
        dest = st.selectbox("Аеропорт призначення (Dest)", dests, index=min(1, len(dests) - 1))
    with c3:
        dep_time_blk = st.selectbox("Часовий інтервал вильоту", time_blocks, index=min(len(time_blocks) - 2, 0))
        distance = st.number_input("Дистанція перельоту (миль)", min_value=50, max_value=5000, value=950, step=50)

    st.write("")
    if st.button("Розрахувати ймовірність затримки", type="primary"):
        payload = {
            "carrier": carrier,
            "origin": origin,
            "dest": dest,
            "day_of_week": day_of_week,
            "dep_time_blk": dep_time_blk,
            "distance": distance,
        }
        resp = requests.post(f"{API_URL}/predict/delay", json=payload, timeout=10).json()

        if "error" in resp:
            st.error(resp["error"])
        else:
            st.markdown("### Результат прогнозування")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Ймовірність затримки (&gt;15 хв)</div>
                    <div class="metric-val">{resp['delay_probability_pct']}%</div>
                    <div class="metric-sub">Рівень: <b>{resp['risk_level']}</b></div>
                </div>
                """, unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Ймовірність вчасного вильоту</div>
                    <div class="metric-val" style="color:#2E6F65 !important;">{resp['on_time_probability_pct']}%</div>
                    <div class="metric-sub">Маршрут: <b>{origin} → {dest}</b></div>
                </div>
                """, unsafe_allow_html=True)
            with m3:
                cache_txt = "HIT (Redis)" if resp["cached"] else "MISS (Модель ML)"
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Швидкість інференсу</div>
                    <div class="metric-val">{resp['latency_ms']} мс</div>
                    <div class="metric-sub">Кешування: <b>{cache_txt}</b></div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("#### Рекомендації системи")
            for r in resp.get("recommendations", []):
                st.info(r)

    st.divider()
    st.subheader("Пакетний CSV-аудит розкладу рейсів")
    uploaded = st.file_uploader("Завантажте CSV-файл із колонками carrier, origin, dest, day_of_week, dep_time_blk, distance", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        proc_df = engineer_features(batch_df)
        local_model = joblib.load(MODEL_PATH)
        probs = local_model.predict_proba(proc_df[NUMERIC_COLS + CATEGORICAL_COLS])[:, 1]
        batch_df["delay_prob_pct"] = (probs * 100).round(2)
        batch_df["risk_level"] = batch_df["delay_prob_pct"].apply(
            lambda p: "Високий" if p >= 30 else ("Помірний" if p >= 18 else "Низький")
        )
        st.dataframe(batch_df.head(50), use_container_width=True)
        st.download_button(
            "Завантажити результати аудиту (CSV)",
            data=batch_df.to_csv(index=False).encode("utf-8"),
            file_name="skyguard_batch_audit.csv",
            mime="text/csv"
        )

# === TAB 2 ===
with tab2:
    st.subheader("Розвідувальна аналітика історичних затримок")
    if stats:
        col_a, col_b = st.columns(2)
        with col_a:
            s_time = pd.Series(stats.get("by_time_blk", {})).reset_index()
            s_time.columns = ["Часовий блок", "Частка затримок (%)"]
            fig1 = px.bar(
                s_time, x="Часовий блок", y="Частка затримок (%)",
                title="Частка затримок рейсів за часом доби",
                color_discrete_sequence=["#6C9BB2"]
            )
            fig1.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font_color="#1E293B")
            st.plotly_chart(fig1, use_container_width=True)

        with col_b:
            s_car = pd.Series(stats.get("by_carrier", {})).reset_index()
            s_car.columns = ["Авіакомпанія", "Частка затримок (%)"]
            fig2 = px.bar(
                s_car, x="Частка затримок (%)", y="Авіакомпанія", orientation="h",
                title="Рейтинг перевізників за рівнем затримок (%)",
                color_discrete_sequence=["#D4A387"]
            )
            fig2.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font_color="#1E293B")
            st.plotly_chart(fig2, use_container_width=True)

        s_day = pd.Series(stats.get("by_day", {})).reset_index()
        s_day.columns = ["День", "Частка затримок (%)"]
        s_day["День тижня"] = s_day["День"].astype(int).map(DAY_MAP)
        fig3 = px.line(
            s_day, x="День тижня", y="Частка затримок (%)", markers=True,
            title="Динаміка затримок авіарейсів протягом тижня",
            color_discrete_sequence=["#4A7C8E"]
        )
        fig3.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font_color="#1E293B")
        st.plotly_chart(fig3, use_container_width=True)

# === TAB 3 ===
with tab3:
    st.subheader("Порівняння алгоритмів машинного навчання та важливість ознак")
    if stats:
        left, right = st.columns([1.3, 1.0])
        with left:
            comp_df = pd.DataFrame(stats.get("model_comparison", []))
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
            fig_m = px.bar(
                comp_df, x="Модель", y=["CV ROC-AUC", "Test ROC-AUC", "F1-Score"],
                barmode="group", title="Порівняння метрик моделей на валідації та тесті",
                color_discrete_sequence=["#88B2C2", "#4A7C8E", "#D9AC90"]
            )
            fig_m.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font_color="#1E293B")
            st.plotly_chart(fig_m, use_container_width=True)

        with right:
            imp_df = pd.DataFrame(stats.get("feature_importance", []))
            fig_i = px.bar(
                imp_df.sort_values("importance", ascending=True),
                x="importance", y="feature", orientation="h",
                title="Важливість ознак (Permutation Importance)",
                labels={"importance": "Падіння ROC-AUC", "feature": "Ознака"},
                color_discrete_sequence=["#6C9BB2"]
            )
            fig_i.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font_color="#1E293B")
            st.plotly_chart(fig_i, use_container_width=True)

# === TAB 4 ===
with tab4:
    st.subheader("Стан мікросервісної інфраструктури та журнал запитів MongoDB")
    s1, s2, s3 = st.columns(3)
    s1.metric("Flask REST API", "Активний" if health.get("flask") else "Помилка")
    s2.metric("Redis Cache (TTL 3600с)", "Підключено" if health.get("redis") else "Вимкнено")
    s3.metric("MongoDB Audit Log", "Підключено" if health.get("mongodb") else "Вимкнено")

    if st.button("Оновити журнал прогнозів"):
        st.rerun()

    try:
        mon = requests.get(f"{API_URL}/monitoring/recent", timeout=3).json()
        st.write(f"Усього зафіксовано прогнозів у базі даних: **{mon.get('total_predictions', 0)}**")
        if mon.get("recent"):
            st.dataframe(pd.DataFrame(mon["recent"]), use_container_width=True, hide_index=True)
        else:
            st.info("Журнал порожній. Виконайте перший розрахунок на вкладці «Калькулятор рейсу».")
    except Exception as e:
        st.warning(f"Не вдалося завантажити журнал: {e}")