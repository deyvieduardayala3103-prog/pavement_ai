"""
PAVEMENT AI - Predicción del deterioro del pavimento rígido (Huánuco, Perú)
Aplicación Streamlit: dashboard, simulador PCI, registro de patologías,
modelo y métricas, carga de datos externos y exportación.

Ejecutar:
    python -m streamlit run app.py
"""
from __future__ import annotations

import io
import json
import uuid
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.modelo import (
    ANTIG_MAX, ESCALA_PCI, HORIZONTE_MAX, RUTA_DATASET, RUTA_METRICAS, RUTA_MODELO,
    anios_hasta_umbral, cargar_dataset, cargar_modelo, clasificar, entrenar,
    es_extrapolacion, guardar, limpiar_dataset, predecir_pci, validar_entradas,
)

RAIZ = Path(__file__).resolve().parent
RUTA_PATOLOGIAS = RAIZ / "data" / "patologias_registradas.csv"
DIR_FOTOS = RAIZ / "data" / "fotos"
TAM_MAX_FOTO_MB = 5
TAM_MAX_EXTERNO_MB = 10

PATOLOGIAS = ["Grietas longitudinales", "Grietas transversales", "Grietas de esquina",
              "Losa dividida", "Despostillamiento", "Escalonamiento"]
SEVERIDADES = ["Baja", "Media", "Alta"]
TRANSITOS = ["Bajo", "Medio", "Alto"]
COLUMNAS_PATOLOGIAS = ["id_registro", "fecha_registro", "tramo", "fecha_inspeccion",
                       "antiguedad", "transito", "tipo_falla", "severidad",
                       "area_afectada_m2", "pci_observado", "observaciones", "foto"]

AZUL_OSCURO = "#0b2545"
CELESTE = "#7dd3fc"
AMARILLO = "#fbbf24"
ROJO = "#f87171"

st.set_page_config(page_title="PAVEMENT AI", page_icon="🛣️", layout="wide")

st.markdown(
    f"""
    <style>
    .hero {{background:{AZUL_OSCURO};padding:28px 32px;border-radius:14px;color:white;margin-bottom:18px}}
    .hero small {{color:{CELESTE};letter-spacing:2px}}
    .hero h1 {{color:white;margin:4px 0 2px 0;font-size:44px}}
    .aviso {{background:#fff7e6;border-left:4px solid #f5a623;padding:10px 14px;border-radius:6px;color:#3b3b3b}}
    div[data-testid="stMetric"] {{background:#eaf3fc;border-radius:10px;padding:12px 16px}}
    </style>
    <div class="hero">
      <small>SENATI / INTELIGENCIA ARTIFICIAL / RETO INDIVIDUAL</small>
      <h1>PAVEMENT AI</h1>
      Predicción del deterioro del pavimento rígido mediante regresión lineal · Huánuco, Perú
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Estado y carga
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _leer_dataset(ruta: str, _mtime: float):
    return cargar_dataset(ruta)


def dataset_base() -> tuple[pd.DataFrame, dict]:
    return _leer_dataset(str(RUTA_DATASET), RUTA_DATASET.stat().st_mtime)


def asegurar_modelo() -> None:
    """Carga el modelo entrenado; si no existe, lo entrena con el dataset base."""
    if "modelo" in st.session_state:
        return
    try:
        modelo, met = cargar_modelo()
    except Exception:
        # No existe el modelo o se guardó con otra versión de scikit-learn: se reentrena
        df, _ = dataset_base()
        modelo, met_obj, _ = entrenar(df)
        guardar(modelo, met_obj)
        met = asdict(met_obj)
    st.session_state.modelo = modelo
    st.session_state.metricas = met
    st.session_state.fuente = st.session_state.get("fuente", "Dataset simulado (60 registros)")


def leer_patologias() -> pd.DataFrame:
    if RUTA_PATOLOGIAS.exists():
        return pd.read_csv(RUTA_PATOLOGIAS)
    return pd.DataFrame(columns=COLUMNAS_PATOLOGIAS)


def limpiar_texto(texto: str, largo: int) -> str:
    """Quita espacios extra y caracteres de control; recorta a un largo máximo."""
    texto = "".join(c for c in (texto or "") if c.isprintable())
    return " ".join(texto.split())[:largo]


def tarjeta_condicion(pci: float) -> str:
    nombre, _ = clasificar(pci)
    return nombre


asegurar_modelo()
modelo = st.session_state.modelo
met = st.session_state.metricas
df_base, resumen_limpieza = dataset_base()

with st.sidebar:
    st.header("Modelo activo")
    st.markdown(f"**PCI = {met['intercepto']:.2f} {met['pendiente']:+.2f} × antigüedad**")
    st.caption(f"Fuente: {st.session_state.fuente}")
    st.metric("R² (prueba)", f"{met['r2']:.3f}")
    st.metric("MAE (prueba)", f"{met['mae']:.2f} pts PCI")
    st.caption(f"Rango entrenado: {met['antig_min']:.0f}–{met['antig_max']:.0f} años")
    st.divider()
    st.subheader("Escala PCI (ASTM D6433)")
    for mn, mx, nombre, color in ESCALA_PCI:
        st.markdown(f"<span style='color:{color}'>■</span> {mn}–{mx} · {nombre}",
                    unsafe_allow_html=True)
    st.divider()
    st.caption("⚠️ Datos SIMULADOS con fines académicos. El modelo no reemplaza la "
               "metodología PCI ni una inspección estructural.")

tabs = st.tabs(["📊 Dashboard", "🔮 Simulador PCI", "📝 Registro de patologías",
                "🧠 Modelo y métricas", "📂 Datos externos", "⬇️ Exportar"])


# --------------------------------------------------------------------------
# 1. Dashboard
# --------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Panel de condición de la red vial (datos simulados)")
    df = df_base.copy()
    df["condicion"] = df["pci"].apply(tarjeta_condicion)
    ultima = df.sort_values("fecha").groupby("tramo").tail(1)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Inspecciones", len(df))
    k2.metric("Tramos evaluados", df["tramo"].nunique())
    k3.metric("PCI promedio (última insp.)", f"{ultima['pci'].mean():.1f}")
    criticos = int((ultima["pci"] <= 55).sum())
    k4.metric("Tramos con PCI ≤ 55", f"{criticos} de {len(ultima)}")

    g1, g2 = st.columns([3, 2])
    with g1:
        x = np.linspace(0, max(15, df["antiguedad"].max() + 2), 100)
        fig = px.scatter(df, x="antiguedad", y="pci", color="transito",
                         hover_data=["tramo", "fecha", "tipo_falla", "severidad"],
                         color_discrete_map={"Bajo": "#38bdf8", "Medio": "#6366f1", "Alto": "#ef4444"},
                         labels={"antiguedad": "Antigüedad (años)", "pci": "PCI observado",
                                 "transito": "Tránsito"},
                         title="PCI vs antigüedad y recta del modelo")
        fig.add_scatter(x=x, y=np.clip(modelo.intercept_ + modelo.coef_[0] * x, 0, 100),
                        mode="lines", name="Modelo", line=dict(color=AMARILLO, dash="dash", width=3))
        fig.update_yaxes(range=[0, 105])
        st.plotly_chart(fig, width="stretch")
    with g2:
        orden = [e[2] for e in ESCALA_PCI]
        colores = {e[2]: e[3] for e in ESCALA_PCI}
        fig = px.bar(ultima.sort_values("pci"), x="pci", y="tramo", orientation="h",
                     color="condicion", color_discrete_map=colores,
                     category_orders={"condicion": orden},
                     labels={"pci": "PCI", "tramo": "Tramo", "condicion": "Condición"},
                     title="Última condición por tramo")
        fig.update_xaxes(range=[0, 100])
        st.plotly_chart(fig, width="stretch")

    g3, g4 = st.columns(2)
    with g3:
        conteo = df.groupby(["tipo_falla", "severidad"]).size().reset_index(name="n")
        fig = px.bar(conteo, x="n", y="tipo_falla", color="severidad", orientation="h",
                     color_discrete_map={"Baja": "#86efac", "Media": "#fcd34d", "Alta": "#f87171"},
                     category_orders={"severidad": SEVERIDADES},
                     labels={"n": "Inspecciones", "tipo_falla": "Falla dominante",
                             "severidad": "Severidad"},
                     title="Fallas dominantes por severidad")
        st.plotly_chart(fig, width="stretch")
    with g4:
        evol = df.sort_values("fecha")
        fig = px.line(evol, x="fecha", y="pci", color="tramo", markers=True,
                      labels={"fecha": "Fecha de inspección", "pci": "PCI", "tramo": "Tramo"},
                      title="Evolución del PCI por tramo")
        st.plotly_chart(fig, width="stretch")

    with st.expander("Ver dataset de entrenamiento (60 registros SIMULADOS)"):
        st.dataframe(df_base, width="stretch", hide_index=True)
        st.caption(f"Limpieza aplicada: {resumen_limpieza}")


# --------------------------------------------------------------------------
# 2. Simulador PCI
# --------------------------------------------------------------------------
def grafico_prediccion(antig: float, horizonte: float, pci_fut: float) -> go.Figure:
    xmax = max(15, antig + horizonte + 1)
    x = np.linspace(0, xmax, 200)
    fig = go.Figure()
    fig.add_scatter(x=df_base["antiguedad"], y=df_base["pci"], mode="markers",
                    name="Historial", marker=dict(color=CELESTE, size=8))
    fig.add_scatter(x=x, y=np.clip(modelo.intercept_ + modelo.coef_[0] * x, 0, 100),
                    mode="lines", name="Modelo", line=dict(color=AMARILLO, dash="dash", width=3))
    fig.add_vrect(x0=met["antig_min"], x1=met["antig_max"], fillcolor="#1e3a5f",
                  opacity=0.35, line_width=0, annotation_text="rango entrenado",
                  annotation_position="top left", annotation_font_color="white")
    fig.add_scatter(x=[antig + horizonte], y=[pci_fut], mode="markers", name="Predicción",
                    marker=dict(color=ROJO, size=18))
    fig.update_layout(plot_bgcolor=AZUL_OSCURO, paper_bgcolor=AZUL_OSCURO,
                      font_color="white", height=420,
                      xaxis_title="Años · Azul: historial · Amarillo: modelo · Rojo: predicción",
                      yaxis_title="PCI", yaxis_range=[0, 105],
                      legend=dict(orientation="h", y=1.12, font=dict(color="white")))
    fig.update_xaxes(gridcolor="#24476b")
    fig.update_yaxes(gridcolor="#24476b")
    return fig


with tabs[1]:
    st.subheader("Centro de análisis vial · Simulador PCI")
    with st.form("simulador"):
        c1, c2 = st.columns(2)
        antig = c1.number_input("Antigüedad actual (años)", min_value=0.0,
                                max_value=float(ANTIG_MAX), value=5.0, step=1.0)
        horizonte = c2.number_input("Horizonte (años)", min_value=0.0,
                                    max_value=float(HORIZONTE_MAX), value=3.0, step=1.0)
        ejecutar = st.form_submit_button("Ejecutar predicción", type="primary",
                                         width="stretch")

    if ejecutar or "ultima_pred" not in st.session_state:
        try:
            validar_entradas(antig, horizonte)
            st.session_state.ultima_pred = (antig, horizonte)
        except ValueError as e:
            st.error(str(e))

    if "ultima_pred" in st.session_state:
        a, h = st.session_state.ultima_pred
        pci_act = predecir_pci(modelo, a)
        pci_fut = predecir_pci(modelo, a + h)
        cond, color = clasificar(pci_fut)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("PCI actual estimado", f"{pci_act:.1f}")
        m2.metric("PCI futuro estimado", f"{pci_fut:.1f}", f"{pci_fut - pci_act:+.1f}")
        m3.metric("Condición futura", cond)
        m4.metric("Pérdida anual del modelo", f"{abs(modelo.coef_[0]):.2f} pts/año")
        if es_extrapolacion(a + h, met) or es_extrapolacion(a, met):
            st.warning(f"⚠️ Extrapolación: el modelo se entrenó con antigüedades entre "
                       f"{met['antig_min']:.0f} y {met['antig_max']:.0f} años. Fuera de ese "
                       "rango la recta puede no representar el deterioro real.")
        if pci_fut in (0.0, 100.0):
            st.info("El valor se limitó al rango 0–100 del índice PCI.")
        st.plotly_chart(grafico_prediccion(a, h, pci_fut), width="stretch", theme=None)
        umbral = anios_hasta_umbral(modelo, 55)
        if umbral:
            st.caption(f"Según el modelo, un tramo típico alcanza PCI 55 (condición Pobre) "
                       f"a los ~{umbral} años: referencia para programar inspecciones y "
                       "mantenimiento antes de ese punto.")

    st.divider()
    st.subheader("Tres escenarios de simulación")
    escenarios = pd.DataFrame([
        {"Escenario": "1. Vía nueva", "Antigüedad": 2, "Horizonte": 3,
         "Lectura": "Interpolación: dentro del rango de datos, predicción confiable."},
        {"Escenario": "2. Vía intermedia", "Antigüedad": 6, "Horizonte": 4,
         "Lectura": "Interpolación: cruza la frontera de condición Pobre dentro del horizonte; conviene mantenimiento preventivo."},
        {"Escenario": "3. Vía antigua", "Antigüedad": 11, "Horizonte": 6,
         "Lectura": "Extrapolación: 17 años está fuera del rango entrenado; el PCI se recorta a 0 y el resultado es solo orientativo."},
    ])
    escenarios["PCI actual"] = escenarios["Antigüedad"].apply(lambda v: predecir_pci(modelo, v))
    escenarios["PCI futuro"] = (escenarios["Antigüedad"] + escenarios["Horizonte"]).apply(
        lambda v: predecir_pci(modelo, v))
    escenarios["Condición futura"] = escenarios["PCI futuro"].apply(tarjeta_condicion)
    escenarios["¿Extrapola?"] = (escenarios["Antigüedad"] + escenarios["Horizonte"]).apply(
        lambda v: "Sí" if es_extrapolacion(v, met) else "No")
    st.dataframe(escenarios[["Escenario", "Antigüedad", "Horizonte", "PCI actual", "PCI futuro",
                             "Condición futura", "¿Extrapola?", "Lectura"]],
                 width="stretch", hide_index=True)
    st.session_state.escenarios = escenarios


# --------------------------------------------------------------------------
# 3. Registro de patologías
# --------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Registro de patologías del pavimento rígido")
    tramos = sorted(df_base["tramo"].unique().tolist())
    with st.form("registro", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        tramo_sel = c1.selectbox("Tramo", tramos + ["Otro (nuevo)"])
        tramo_nuevo = c1.text_input("Código del tramo nuevo", max_chars=12,
                                    help="Solo si eligió 'Otro'. Ej.: T11")
        fecha_insp = c2.date_input("Fecha de inspección", value=date.today(),
                                   max_value=date.today())
        antig_reg = c3.number_input("Antigüedad del pavimento (años)", 0, ANTIG_MAX, 5)
        c4, c5, c6 = st.columns(3)
        tipo = c4.selectbox("Tipo de falla", PATOLOGIAS)
        sev = c5.selectbox("Severidad", SEVERIDADES)
        transito = c6.selectbox("Tránsito", TRANSITOS, index=1)
        c7, c8 = st.columns(2)
        area = c7.number_input("Área afectada (m²)", min_value=0.0, max_value=5000.0,
                               value=1.0, step=0.5)
        pci_obs = c8.number_input("PCI observado (evaluación técnica, opcional; -1 = sin dato)",
                                  min_value=-1.0, max_value=100.0, value=-1.0, step=1.0)
        obs = st.text_area("Observaciones", max_chars=300)
        foto = st.file_uploader("Fotografía (JPG/PNG, máx. 5 MB)", type=["jpg", "jpeg", "png"])
        guardar_reg = st.form_submit_button("Guardar registro", type="primary")

    if guardar_reg:
        errores = []
        if tramo_sel == "Otro (nuevo)":
            codigo = limpiar_texto(tramo_nuevo, 12).upper()
            if not codigo or not codigo.replace("-", "").isalnum():
                errores.append("Ingrese un código de tramo válido (letras, números o guion).")
        else:
            codigo = tramo_sel
        nombre_foto = ""
        if foto is not None:
            if foto.size > TAM_MAX_FOTO_MB * 1024 * 1024:
                errores.append(f"La foto supera {TAM_MAX_FOTO_MB} MB.")
            else:
                try:
                    img = Image.open(foto)
                    img.verify()                       # comprueba que sea una imagen real
                    foto.seek(0)
                    img = Image.open(foto).convert("RGB")
                    img.thumbnail((1600, 1600))
                    DIR_FOTOS.mkdir(parents=True, exist_ok=True)
                    nombre_foto = f"{uuid.uuid4().hex[:12]}.jpg"   # nombre seguro, no el del usuario
                except Exception:
                    errores.append("El archivo no es una imagen válida.")
        if errores:
            for e in errores:
                st.error(e)
        else:
            if nombre_foto:
                img.save(DIR_FOTOS / nombre_foto, "JPEG", quality=85)
            nuevo = pd.DataFrame([{
                "id_registro": f"PAT-{uuid.uuid4().hex[:6].upper()}",
                "fecha_registro": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                "tramo": codigo,
                "fecha_inspeccion": fecha_insp.isoformat(),
                "antiguedad": int(antig_reg),
                "transito": transito,
                "tipo_falla": tipo,
                "severidad": sev,
                "area_afectada_m2": float(area),
                "pci_observado": None if pci_obs < 0 else float(pci_obs),
                "observaciones": limpiar_texto(obs, 300),
                "foto": nombre_foto,
            }])
            pd.concat([leer_patologias(), nuevo], ignore_index=True).to_csv(
                RUTA_PATOLOGIAS, index=False, encoding="utf-8")
            pci_mod = predecir_pci(modelo, antig_reg)
            st.success(f"Registro guardado para el tramo {codigo}. PCI estimado por el modelo "
                       f"para {antig_reg} años: {pci_mod} ({tarjeta_condicion(pci_mod)}).")

    reg = leer_patologias()
    st.markdown(f"**Registros guardados: {len(reg)}**")
    if len(reg):
        f1, f2 = st.columns(2)
        filtro_tipo = f1.multiselect("Filtrar por falla", PATOLOGIAS)
        filtro_sev = f2.multiselect("Filtrar por severidad", SEVERIDADES)
        vista = reg.copy()
        if filtro_tipo:
            vista = vista[vista["tipo_falla"].isin(filtro_tipo)]
        if filtro_sev:
            vista = vista[vista["severidad"].isin(filtro_sev)]
        st.dataframe(vista, width="stretch", hide_index=True)
        g1, g2 = st.columns(2)
        with g1:
            fig = px.histogram(vista, x="tipo_falla", color="severidad", barmode="group",
                               category_orders={"severidad": SEVERIDADES},
                               color_discrete_map={"Baja": "#86efac", "Media": "#fcd34d",
                                                   "Alta": "#f87171"},
                               labels={"tipo_falla": "Falla", "count": "Registros"},
                               title="Patologías registradas")
            st.plotly_chart(fig, width="stretch")
        with g2:
            fotos = vista[vista["foto"].fillna("") != ""]
            st.markdown("**Fotografías**")
            if fotos.empty:
                st.caption("Sin fotografías en la selección.")
            cols = st.columns(3)
            for i, (_, fila) in enumerate(fotos.tail(6).iterrows()):
                ruta = DIR_FOTOS / Path(str(fila["foto"])).name
                if ruta.exists():
                    cols[i % 3].image(str(ruta), caption=f"{fila['tramo']} · {fila['tipo_falla']}")
        st.download_button("Descargar registros (CSV)", vista.to_csv(index=False).encode("utf-8"),
                           "patologias_registradas.csv", "text/csv")


# --------------------------------------------------------------------------
# 4. Modelo y métricas
# --------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Entrenamiento y evaluación del modelo")
    c1, c2 = st.columns([2, 1])
    metodo = c1.radio("Separación entrenamiento / prueba",
                      ["tramo", "cronologico"], horizontal=True,
                      format_func=lambda m: "Por tramo (tramos completos a prueba)"
                      if m == "tramo" else "Cronológica (inspecciones más recientes a prueba)")
    if c2.button("Reentrenar con dataset simulado", width="stretch"):
        nuevo_mod, nuevo_met, _ = entrenar(df_base, metodo)
        guardar(nuevo_mod, nuevo_met)
        st.session_state.modelo = nuevo_mod
        st.session_state.metricas = asdict(nuevo_met)
        st.session_state.fuente = "Dataset simulado (60 registros)"
        st.rerun()

    _, _, resultados = entrenar(df_base, met.get("metodo_split", "tramo")) \
        if st.session_state.fuente.startswith("Dataset simulado") else (None, None, None)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² (prueba)", f"{met['r2']:.4f}")
    m2.metric("MAE (prueba)", f"{met['mae']:.2f} pts")
    m3.metric("RMSE (prueba)", f"{met['rmse']:.2f} pts")
    m4.metric("Entrenamiento / prueba", f"{met['n_train']} / {met['n_test']}")
    st.markdown(f"**Ecuación:** `PCI = {met['intercepto']:.2f} {met['pendiente']:+.2f} × antigüedad` "
                f"· separación: **{met['metodo_split']}** · tramos de prueba: {', '.join(met['tramos_test'])}")

    if resultados is not None:
        g1, g2 = st.columns(2)
        with g1:
            fig = px.scatter(resultados, x="pci", y="pci_predicho", color="tramo",
                             labels={"pci": "PCI real", "pci_predicho": "PCI predicho"},
                             title="Real vs predicho (conjunto de prueba)")
            fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100,
                          line=dict(dash="dot", color="gray"))
            st.plotly_chart(fig, width="stretch")
        with g2:
            fig = px.bar(resultados.sort_values("antiguedad"), x=resultados.index.astype(str),
                         y="error", color="tramo",
                         labels={"x": "Inspección de prueba", "error": "Error (real − predicho)"},
                         title="Residuos en prueba")
            st.plotly_chart(fig, width="stretch")
        st.dataframe(resultados[["id_inspeccion", "tramo", "fecha", "antiguedad", "transito",
                                 "pci", "pci_predicho", "error"]],
                     width="stretch", hide_index=True)

    with st.expander("Interpretación (preguntas de sustentación)"):
        st.markdown(f"""
- **¿Qué representa la pendiente?** {met['pendiente']:.2f}: por cada año adicional de servicio
  el PCI baja en promedio **{abs(met['pendiente']):.2f} puntos**. El intercepto
  ({met['intercepto']:.2f}) es el PCI teórico al año 0; supera 100 porque la recta no conoce el
  tope del índice, por eso las predicciones se limitan a 0–100.
- **¿Qué significa MAE?** El error absoluto medio: en tramos que el modelo no vio, la predicción se
  aleja en promedio **{met['mae']:.2f} puntos PCI** del valor observado. RMSE ({met['rmse']:.2f})
  penaliza más los errores grandes.
- **¿Por qué no basta la antigüedad?** El deterioro depende también del tránsito (cargas por eje),
  drenaje, clima, calidad del concreto, juntas y mantenimiento. En los datos, tramos de la misma
  edad con tránsito Alto tienen PCI menor que los de tránsito Bajo; un solo predictor no lo captura.
- **¿Qué riesgos tiene extrapolar?** Fuera de {met['antig_min']:.0f}–{met['antig_max']:.0f} años la
  recta sigue bajando sin límite (PCI negativo) y el deterioro real no es lineal: suele acelerarse
  al final de la vida útil. Las predicciones fuera del rango son solo orientativas.
""")


# --------------------------------------------------------------------------
# 5. Datos externos
# --------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Cargar datos externos de inspecciones")
    st.markdown(
        "Suba un archivo CSV o Excel con inspecciones reales (por ejemplo, de la municipalidad). "
        "Columnas obligatorias: **antiguedad** y **pci**. Opcionales: tramo, fecha, transito, "
        "tipo_falla, severidad. Se aceptan alias como *antigüedad*, *edad*, *pci_observado*.")
    plantilla = pd.DataFrame({
        "tramo": ["T20", "T20"], "fecha": ["2024-05-10", "2025-06-12"],
        "antiguedad": [4, 5], "transito": ["Medio", "Medio"],
        "tipo_falla": ["Despostillamiento", "Grietas transversales"],
        "severidad": ["Baja", "Media"], "pci": [82, 74]})
    st.download_button("Descargar plantilla CSV", plantilla.to_csv(index=False).encode("utf-8"),
                       "plantilla_datos_externos.csv", "text/csv")

    archivo = st.file_uploader("Archivo de datos externos", type=["csv", "xlsx"])
    if archivo is not None:
        if archivo.size > TAM_MAX_EXTERNO_MB * 1024 * 1024:
            st.error(f"El archivo supera {TAM_MAX_EXTERNO_MB} MB.")
        else:
            try:
                if archivo.name.lower().endswith(".xlsx"):
                    crudo = pd.read_excel(archivo)
                else:
                    contenido = archivo.getvalue()
                    try:
                        crudo = pd.read_csv(io.BytesIO(contenido), sep=None, engine="python")
                    except UnicodeDecodeError:
                        crudo = pd.read_csv(io.BytesIO(contenido), sep=None, engine="python",
                                            encoding="latin-1")
                externo, resumen_ext = limpiar_dataset(crudo)
                externo["origen"] = "EXTERNO"
                st.success(f"Archivo válido: {resumen_ext['registros_finales']} registros útiles.")
                st.caption(f"Limpieza: {resumen_ext}")
                st.dataframe(externo.head(20), width="stretch", hide_index=True)

                modo = st.radio("¿Cómo usar estos datos?",
                                ["Combinar con el dataset simulado", "Usar solo los datos externos"],
                                horizontal=True)
                metodo_ext = st.radio("Separación", ["tramo", "cronologico"], horizontal=True,
                                      key="split_ext")
                datos = (pd.concat([df_base.assign(origen="SIMULADO"), externo], ignore_index=True)
                         if modo.startswith("Combinar") else externo)

                if st.button("Entrenar y comparar", type="primary"):
                    try:
                        mod_ext, met_ext, _ = entrenar(datos, metodo_ext)
                        st.session_state.candidato = (mod_ext, asdict(met_ext), modo, len(datos))
                    except ValueError as e:
                        st.error(str(e))

                if "candidato" in st.session_state:
                    mod_ext, met_ext, modo_c, n_c = st.session_state.candidato
                    comp = pd.DataFrame({
                        "Métrica": ["Intercepto", "Pendiente", "R²", "MAE", "RMSE", "Registros"],
                        "Modelo activo": [met["intercepto"], met["pendiente"], met["r2"],
                                          met["mae"], met["rmse"], met["n_train"] + met["n_test"]],
                        "Modelo con datos externos": [met_ext["intercepto"], met_ext["pendiente"],
                                                      met_ext["r2"], met_ext["mae"],
                                                      met_ext["rmse"], n_c]})
                    st.dataframe(comp, width="stretch", hide_index=True)
                    fig = px.scatter(datos, x="antiguedad", y="pci", color="origen",
                                     title="Datos usados en el nuevo entrenamiento")
                    xs = np.linspace(0, datos["antiguedad"].max() + 2, 50)
                    fig.add_scatter(x=xs, y=np.clip(mod_ext.intercept_ + mod_ext.coef_[0] * xs, 0, 100),
                                    mode="lines", name="Nuevo modelo",
                                    line=dict(color=AMARILLO, dash="dash"))
                    st.plotly_chart(fig, width="stretch")
                    if st.button("Activar este modelo en la app"):
                        st.session_state.modelo = mod_ext
                        st.session_state.metricas = met_ext
                        st.session_state.fuente = f"{modo_c} ({n_c} registros)"
                        del st.session_state.candidato
                        st.rerun()
            except ValueError as e:
                st.error(f"Archivo no válido: {e}")
            except Exception:
                st.error("No se pudo leer el archivo. Verifique que sea un CSV o XLSX con encabezados.")


# --------------------------------------------------------------------------
# 6. Exportar
# --------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Exportar resultados")
    c1, c2 = st.columns(2)
    c1.download_button("Dataset simulado (CSV)", df_base.to_csv(index=False).encode("utf-8"),
                       "inspecciones_simuladas.csv", "text/csv", width="stretch")
    c2.download_button("Métricas del modelo (JSON)",
                       json.dumps(met, indent=2, ensure_ascii=False).encode("utf-8"),
                       "metricas.json", "application/json", width="stretch")
    pred_tabla = df_base[["id_inspeccion", "tramo", "fecha", "antiguedad", "pci"]].copy()
    pred_tabla["pci_predicho"] = pred_tabla["antiguedad"].apply(lambda v: predecir_pci(modelo, v))
    pred_tabla["condicion_predicha"] = pred_tabla["pci_predicho"].apply(tarjeta_condicion)
    c1.download_button("Predicciones por inspección (CSV)",
                       pred_tabla.to_csv(index=False).encode("utf-8"),
                       "predicciones_pci.csv", "text/csv", width="stretch")
    c2.download_button("Registros de patologías (CSV)",
                       leer_patologias().to_csv(index=False).encode("utf-8"),
                       "patologias_registradas.csv", "text/csv", width="stretch")
    if "escenarios" in st.session_state:
        c1.download_button("Tres escenarios (CSV)",
                           st.session_state.escenarios.to_csv(index=False).encode("utf-8"),
                           "escenarios_pci.csv", "text/csv", width="stretch")

st.markdown("<div class='aviso'>El PCI observado debe provenir de una evaluación técnica; el modelo "
            "no reemplaza la metodología PCI ni una inspección estructural. Datos ficticios.</div>",
            unsafe_allow_html=True)
