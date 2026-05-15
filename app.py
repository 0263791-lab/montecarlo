import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats

st.set_page_config(
    page_title="Monte Carlo — Riesgo de Fraude Externo",
    page_icon="🏦",
    layout="wide",
)

# ── Encabezado ──────────────────────────────────────────────────────────────
st.title("🏦 Simulación Monte Carlo: Riesgo de Fraude Externo")
st.markdown(
    """
    Modelo de pérdida operacional para un banco retail ficticio.  
    El número de incidentes sigue una distribución **Poisson** y la severidad por incidente una **Lognormal**,
    conforme al estándar de riesgo operacional de **Basilea II/III**.
    """
)
st.divider()

# ── Sidebar: parámetros ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Parámetros del modelo")

    st.subheader("Frecuencia de incidentes (Poisson)")
    lambda_fraude = st.slider(
        "Número esperado de incidentes por año (λ)",
        min_value=10, max_value=500, value=120, step=5,
        help="Media de la distribución Poisson que determina cuántos fraudes ocurren en un año.",
    )

    st.subheader("Severidad por incidente (Lognormal)")
    mu_log = st.slider(
        "Media logarítmica (μ)",
        min_value=6.0, max_value=12.0, value=9.5, step=0.1,
        help="Media del logaritmo de la pérdida. Con μ=9.5, la mediana es ≈ $13,360 MXN.",
    )
    sigma_log = st.slider(
        "Desviación estándar logarítmica (σ)",
        min_value=0.2, max_value=2.5, value=1.2, step=0.1,
        help="Variabilidad de las pérdidas. Valores altos implican colas pesadas.",
    )

    st.subheader("Simulación")
    n_sim = st.select_slider(
        "Número de escenarios",
        options=[1_000, 5_000, 10_000, 50_000],
        value=10_000,
    )
    nivel_confianza = st.slider(
        "Nivel de confianza (%)",
        min_value=90, max_value=99, value=95, step=1,
    )
    semilla = st.number_input("Semilla aleatoria", value=42, step=1)

    ejecutar = st.button("▶ Ejecutar simulación", type="primary", use_container_width=True)

# ── Lógica de simulación ─────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def simular(lambda_f, mu, sigma, n, confianza, seed):
    rng = np.random.default_rng(int(seed))
    # Frecuencia: número de incidentes por escenario
    frecuencias = rng.poisson(lam=lambda_f, size=n)
    # Severidad: pérdida agregada por escenario
    perdidas = np.array([
        rng.lognormal(mean=mu, sigma=sigma, size=k).sum() if k > 0 else 0.0
        for k in frecuencias
    ])
    alpha = confianza / 100
    var = np.quantile(perdidas, alpha)
    cvar = perdidas[perdidas >= var].mean()
    return perdidas, var, cvar, frecuencias

if ejecutar or "perdidas" not in st.session_state:
    with st.spinner("Corriendo simulación…"):
        perdidas, var, cvar, frecuencias = simular(
            lambda_fraude, mu_log, sigma_log, n_sim, nivel_confianza, semilla
        )
    st.session_state.perdidas = perdidas
    st.session_state.var = var
    st.session_state.cvar = cvar
    st.session_state.frecuencias = frecuencias
else:
    perdidas = st.session_state.perdidas
    var = st.session_state.var
    cvar = st.session_state.cvar
    frecuencias = st.session_state.frecuencias

# ── Métricas principales ─────────────────────────────────────────────────────
st.subheader("📊 Resultados principales")
col1, col2, col3, col4 = st.columns(4)

media_perdida = perdidas.mean()
mediana_perdida = np.median(perdidas)

col1.metric(
    label="Pérdida esperada (media)",
    value=f"${media_perdida:,.0f}",
    help="Pérdida promedio anual estimada a través de los escenarios simulados.",
)
col2.metric(
    label="Pérdida mediana",
    value=f"${mediana_perdida:,.0f}",
)
col3.metric(
    label=f"VaR al {nivel_confianza}%",
    value=f"${var:,.0f}",
    help=f"El {100 - nivel_confianza}% de los escenarios superan esta pérdida.",
)
col4.metric(
    label=f"CVaR al {nivel_confianza}%",
    value=f"${cvar:,.0f}",
    help="Pérdida esperada dado que se supera el VaR (Expected Shortfall).",
)

st.divider()

# ── Gráficas ─────────────────────────────────────────────────────────────────
col_izq, col_der = st.columns(2)

with col_izq:
    st.subheader("Distribución de pérdidas anuales")

    fig1, ax1 = plt.subplots(figsize=(7, 4))
    ax1.hist(perdidas / 1e6, bins=80, color="#1f77b4", alpha=0.75, edgecolor="none", density=True)
    ax1.axvline(var / 1e6, color="#d62728", linewidth=2, linestyle="--", label=f"VaR {nivel_confianza}%")
    ax1.axvline(cvar / 1e6, color="#ff7f0e", linewidth=2, linestyle=":", label=f"CVaR {nivel_confianza}%")
    ax1.axvline(media_perdida / 1e6, color="#2ca02c", linewidth=1.5, linestyle="-", label="Media")
    ax1.set_xlabel("Pérdida anual (millones MXN)", fontsize=11)
    ax1.set_ylabel("Densidad", fontsize=11)
    ax1.legend(fontsize=10)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    fig1.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

with col_der:
    st.subheader("Función de distribución acumulada (CDF)")

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    sorted_perdidas = np.sort(perdidas)
    cdf = np.arange(1, len(sorted_perdidas) + 1) / len(sorted_perdidas)
    ax2.plot(sorted_perdidas / 1e6, cdf, color="#1f77b4", linewidth=1.5)
    ax2.axvline(var / 1e6, color="#d62728", linewidth=2, linestyle="--",
                label=f"VaR {nivel_confianza}% = ${var/1e6:.2f}M")
    ax2.axhline(nivel_confianza / 100, color="#d62728", linewidth=1, linestyle="--", alpha=0.5)
    ax2.set_xlabel("Pérdida anual (millones MXN)", fontsize=11)
    ax2.set_ylabel("Probabilidad acumulada", fontsize=11)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    ax2.legend(fontsize=10)
    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

st.divider()

# ── Frecuencia e interpretación ──────────────────────────────────────────────
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Distribución de frecuencia de incidentes")
    fig3, ax3 = plt.subplots(figsize=(7, 3.5))
    bins_frec = range(int(frecuencias.min()), int(frecuencias.max()) + 2)
    ax3.hist(frecuencias, bins=bins_frec, color="#9467bd", alpha=0.75, edgecolor="none", density=True)
    # Curva Poisson teórica
    x_poisson = np.arange(int(frecuencias.min()), int(frecuencias.max()) + 1)
    ax3.plot(x_poisson, stats.poisson.pmf(x_poisson, mu=lambda_fraude),
             "ko-", markersize=3, linewidth=1, label=f"Poisson(λ={lambda_fraude})")
    ax3.set_xlabel("Número de incidentes por año", fontsize=11)
    ax3.set_ylabel("Densidad / probabilidad", fontsize=11)
    ax3.legend(fontsize=10)
    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

with col_b:
    st.subheader("Interpretación del riesgo")
    prob_superar_var = (1 - nivel_confianza / 100) * 100
    perdida_max = perdidas.max()
    pct99 = np.quantile(perdidas, 0.99)

    st.markdown(f"""
    | Métrica | Valor |
    |---------|-------|
    | Escenarios simulados | {n_sim:,} |
    | Incidentes esperados (λ) | {lambda_fraude} por año |
    | Pérdida mínima simulada | ${perdidas.min():,.0f} |
    | Pérdida máxima simulada | ${perdida_max:,.0f} |
    | Percentil 99 | ${pct99:,.0f} |
    | VaR {nivel_confianza}% | ${var:,.0f} |
    | CVaR {nivel_confianza}% | ${cvar:,.0f} |
    | Prob. de superar VaR | {prob_superar_var:.0f}% de los años |
    """)

st.divider()

# ── Tabla de percentiles ─────────────────────────────────────────────────────
with st.expander("📋 Tabla completa de percentiles"):
    percentiles = [50, 75, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 99.5, 99.9]
    valores = [np.quantile(perdidas, p / 100) for p in percentiles]
    df_pct = pd.DataFrame({"Percentil (%)": percentiles, "Pérdida anual (MXN)": valores})
    df_pct["Pérdida anual (MXN)"] = df_pct["Pérdida anual (MXN)"].map(lambda x: f"${x:,.0f}")
    st.dataframe(df_pct, use_container_width=True, hide_index=True)

# ── Pie de página ─────────────────────────────────────────────────────────────
st.caption(
    "Modelo de riesgo operacional — Fraude Externo | "
    "Distribución de frecuencia: Poisson | Distribución de severidad: Lognormal | "
    "Empresa ficticia con fines académicos."
)
