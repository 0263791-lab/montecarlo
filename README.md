# 🏦 Monte Carlo — Riesgo de Fraude Externo

Simulación Monte Carlo de pérdidas por fraude externo en un banco retail ficticio, construida con **Python** y **Streamlit**.

## Descripción del modelo

El modelo de pérdida operacional sigue el enfoque estándar de **Basilea II/III** (Loss Distribution Approach):

$$L = \sum_{i=1}^{N} X_i$$

donde:
- $N \sim \text{Poisson}(\lambda)$ — número de incidentes de fraude en el año
- $X_i \sim \text{Lognormal}(\mu, \sigma)$ — pérdida económica por cada incidente

Se corren **n** escenarios independientes y se estiman:
- **VaR** (Value at Risk) al nivel de confianza seleccionado
- **CVaR / Expected Shortfall** — pérdida esperada en la cola

## Parámetros configurables (sidebar)

| Parámetro | Descripción |
|-----------|-------------|
| λ (lambda) | Número esperado de incidentes por año |
| μ (mu) | Media logarítmica de la severidad |
| σ (sigma) | Desviación estándar logarítmica |
| Escenarios | 1,000 / 5,000 / 10,000 / 50,000 |
| Nivel de confianza | 90% – 99% |
| Semilla | Reproducibilidad de resultados |

## Tecnologías

- **Python 3.11+**
- **Streamlit** — interfaz web interactiva
- **NumPy** — simulación vectorizada
- **SciPy** — distribuciones de probabilidad
- **Matplotlib** — visualizaciones
- **Pandas** — tabla de percentiles

## Cómo ejecutar localmente

```bash
git clone https://github.com/TU_USUARIO/montecarlo-fraude.git
cd montecarlo-fraude
pip install -r requirements.txt
streamlit run app.py
```

## Estructura del repositorio

```
montecarlo-fraude/
├── app.py            # Aplicación Streamlit principal
├── requirements.txt  # Dependencias de Python
└── README.md         # Este archivo
```

## Referencia teórica

- Basel Committee on Banking Supervision (2006). *International Convergence of Capital Measurement and Capital Standards* (Basilea II). BIS.
- McNeil, A., Frey, R., & Embrechts, P. (2015). *Quantitative Risk Management*. Princeton University Press.

---

> Proyecto académico con fines de aprendizaje. Los parámetros y resultados son ficticios.
