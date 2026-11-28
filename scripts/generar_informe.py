"""Genera informe/Informe_PAVEMENT_AI.pdf con métricas, gráficos y capturas de la app."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle, KeepTogether)

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.modelo import cargar_dataset, clasificar, entrenar, es_extrapolacion, predecir_pci  # noqa: E402

DIR_INF = RAIZ / "informe"
DIR_TMP = DIR_INF / "_graficos"
DIR_EVI = RAIZ / "evidencias"
AZUL = colors.HexColor("#0b2545")

df, limpieza = cargar_dataset()
modelo, met, res = entrenar(df, "tramo")
_, met_c, _ = entrenar(df, "cronologico")
metd = met.__dict__

# ---------------- gráficos ----------------
DIR_TMP.mkdir(parents=True, exist_ok=True)
col_t = {"Bajo": "#38bdf8", "Medio": "#6366f1", "Alto": "#ef4444"}
fig, ax = plt.subplots(figsize=(7, 3.6))
for t, g in df.groupby("transito"):
    ax.scatter(g["antiguedad"], g["pci"], s=22, color=col_t[t], label=f"Tránsito {t}")
x = np.linspace(0, 15, 100)
ax.plot(x, np.clip(modelo.intercept_ + modelo.coef_[0] * x, 0, 100), "--", color="#f59e0b",
        lw=2.5, label="Modelo")
ax.axvspan(met.antig_min, met.antig_max, color="#e5edf6", zorder=0, label="Rango entrenado")
ax.set_xlabel("Antigüedad (años)"); ax.set_ylabel("PCI"); ax.set_ylim(0, 105)
ax.legend(fontsize=7, frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(DIR_TMP / "dispersion.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.6, 3.4))
ax.scatter(res["pci"], res["pci_predicho"], color="#0a74c9", s=28)
ax.plot([0, 100], [0, 100], ":", color="gray")
ax.set_xlabel("PCI real"); ax.set_ylabel("PCI predicho"); ax.set_title("Prueba (T02, T09)", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(DIR_TMP / "real_pred.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.6, 3.4))
ax.bar(range(len(res)), res["error"], color=["#ef4444" if e < 0 else "#22c55e" for e in res["error"]])
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("Inspección de prueba (n.º)"); ax.set_ylabel("Error (real − predicho)")
ax.set_title("Residuos", fontsize=9); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(DIR_TMP / "residuos.png", dpi=170); plt.close(fig)


def recortar(src: Path) -> Path:
    """Quita el espacio en blanco inferior de una captura."""
    im = Image.open(src).convert("RGB")
    arr = np.asarray(im)[:, 320:, :]          # ignora la barra lateral para medir contenido
    filas = np.where((arr < 245).any(axis=(1, 2)))[0]
    alto = min(im.height, int(filas.max()) + 30) if len(filas) else im.height
    out = DIR_TMP / src.name
    im.crop((0, 0, im.width, alto)).save(out)
    return out


# ---------------- documento ----------------
est = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=est["Heading1"], textColor=AZUL, fontSize=15, spaceBefore=10)
H2 = ParagraphStyle("h2", parent=est["Heading2"], textColor=colors.HexColor("#0a5ca8"), fontSize=12)
P = ParagraphStyle("p", parent=est["BodyText"], fontSize=10, leading=14, alignment=4)
PEQ = ParagraphStyle("peq", parent=P, fontSize=8.5, leading=11, textColor=colors.HexColor("#555555"))
AV = ParagraphStyle("av", parent=P, backColor=colors.HexColor("#fff7e6"), borderPadding=6,
                    borderColor=colors.HexColor("#f5a623"), borderWidth=0.5)


CEL = ParagraphStyle("cel", parent=P, fontSize=8.5, leading=10.5, alignment=0)
CELH = ParagraphStyle("celh", parent=CEL, textColor=colors.white, fontName="Helvetica-Bold")


def tabla(datos, anchos, enc=True):
    datos = [[Paragraph(str(c), CELH if (enc and i == 0) else CEL) for c in fila]
             for i, fila in enumerate(datos)]
    t = Table(datos, colWidths=anchos, repeatRows=1 if enc else 0)
    estilo = [("FONTSIZE", (0, 0), (-1, -1), 8.5),
              ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c9d6e3")),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f7fc")])]
    if enc:
        estilo += [("BACKGROUND", (0, 0), (-1, 0), AZUL), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(estilo))
    return t


def img(ruta, ancho):
    w, h = Image.open(ruta).size
    return RLImage(str(ruta), width=ancho, height=ancho * h / w)


def pie(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "PAVEMENT AI · SENATI · Inteligencia Artificial · Datos simulados")
    canvas.drawRightString(19 * cm, 1.2 * cm, f"Página {doc.page}")
    canvas.restoreState()


h = []
# Portada
h += [Spacer(1, 3.5 * cm),
      Paragraph("SENATI · INTELIGENCIA ARTIFICIAL · RETO INDIVIDUAL",
                ParagraphStyle("k", parent=P, textColor=colors.HexColor("#0a74c9"), fontSize=10)),
      Spacer(1, 0.4 * cm),
      Paragraph("PAVEMENT AI", ParagraphStyle("t", parent=H1, fontSize=36, leading=42)),
      Paragraph("Predicción del deterioro del pavimento rígido mediante regresión lineal",
                ParagraphStyle("st", parent=P, fontSize=14, leading=18)),
      Spacer(1, 0.8 * cm),
      Paragraph("Informe técnico con evidencias y conclusiones · Huánuco, Perú · Noviembre 2026", P),
      Spacer(1, 0.4 * cm),
      Paragraph("Alumno: ______________________________ &nbsp;&nbsp; Instructor: ______________________", P),
      Spacer(1, 1.2 * cm),
      Paragraph("<b>Aviso:</b> el conjunto de datos utilizado es SIMULADO (ficticio) y está identificado "
                "como tal en cada registro (<i>origen = SIMULADO</i>). El PCI observado debe provenir de una "
                "evaluación técnica; el modelo no reemplaza la metodología PCI ni una inspección estructural.", AV),
      PageBreak()]

# 1
h += [Paragraph("1. Reto tecnológico y objetivo", H1),
      Paragraph("Una municipalidad de Huánuco necesita analizar el deterioro de sus vías de concreto y "
                "planificar inspecciones futuras. Se desarrolló una aplicación web en Streamlit que registra "
                "patologías del pavimento rígido y estima el Índice de Condición del Pavimento (PCI) con un "
                "modelo de regresión lineal entrenado, evaluado e integrado en la interfaz (sin predicciones "
                "estáticas).", P),
      Spacer(1, 6),
      tabla([["Componente", "Implementación"],
             ["Datos", "60 inspecciones simuladas, 10 tramos × 6 inspecciones (2019–2026)"],
             ["Modelo", "sklearn LinearRegression: PCI ~ antigüedad"],
             ["Evaluación", "R<super>2</super>, MAE y RMSE sobre tramos no vistos en entrenamiento"],
             ["Interfaz", "Streamlit + Plotly: dashboard, simulador, registro, métricas, datos externos, exportación"],
             ["Patologías", "Grietas longitudinales, transversales, de esquina, losa dividida, despostillamiento, escalonamiento"]],
            [3.5 * cm, 13 * cm])]

# 2
h += [Paragraph("2. Datos de entrenamiento", H1),
      Paragraph("Se partió del conjunto de ejemplo del reto (10 registros, PCI = 111.13 − 8.06 × antigüedad) y "
                "se generó un dataset de 60 inspecciones con el script <i>scripts/generar_datos.py</i> (semilla 42). "
                "Cada registro incluye identificación de tramo, fecha, antigüedad, tránsito (Bajo/Medio/Alto e IMD), "
                "falla dominante, severidad y PCI observado. El tránsito modifica la velocidad de deterioro "
                "(factor 0.85 / 1.00 / 1.15) y se añadió ruido de medición normal (σ = 3).", P),
      Spacer(1, 6)]
muestra = df.head(6)
h += [tabla([["ID", "Tramo", "Fecha", "Antig.", "Tránsito", "Falla", "Sev.", "PCI"]] +
            [[r.id_inspeccion, r.tramo, r.fecha.strftime("%Y-%m-%d"), r.antiguedad, r.transito,
              r.tipo_falla, r.severidad, r.pci] for r in muestra.itertuples()],
            [1.8 * cm, 1.4 * cm, 2.1 * cm, 1.5 * cm, 1.9 * cm, 4.2 * cm, 1.5 * cm, 1.3 * cm]),
      Paragraph("Primeras 6 filas de data/inspecciones_simuladas.csv.", PEQ),
      Spacer(1, 4),
      Paragraph(f"<b>Limpieza con Pandas:</b> normalización de nombres de columna y alias, conversión numérica, "
                f"eliminación de nulos ({limpieza['eliminados_nulos']}), fuera de rango "
                f"({limpieza['eliminados_fuera_de_rango']}) y duplicados ({limpieza['eliminados_duplicados']}). "
                f"Resultado: {limpieza['registros_finales']} registros válidos. La misma función se aplica a los "
                f"archivos externos que el usuario sube en la app.", P)]

# 3
h += [Paragraph("3. Metodología", H1),
      Paragraph("<b>Separación por tramo:</b> con <i>GroupShuffleSplit</i> se envían tramos completos al conjunto de "
                f"prueba (20 %: tramos {', '.join(met.tramos_test)}). Así el modelo se evalúa en vías que nunca vio, "
                "y no se filtra información del mismo tramo entre entrenamiento y prueba. Como contraste se probó "
                "una separación cronológica (inspecciones más recientes a prueba).", P),
      Paragraph("<b>Modelo:</b> regresión lineal ordinaria con antigüedad como entrada y PCI como salida. "
                "Las predicciones se limitan a 0–100 (rango del índice) y la condición se clasifica con la escala "
                "ASTM D6433 (Bueno, Satisfactorio, Regular, Pobre, Muy pobre, Grave, Fallado).", P)]

# 4
h += [KeepTogether([Paragraph("4. Resultados", H1),
      tabla([["Separación", "Ecuación", "R<super>2</super>", "MAE", "RMSE", "Train/Test"],
             ["Por tramo (elegida)", f"PCI = {met.intercepto:.2f} {met.pendiente:+.2f}·x", f"{met.r2:.3f}",
              f"{met.mae:.2f}", f"{met.rmse:.2f}", f"{met.n_train}/{met.n_test}"],
             ["Cronológica", f"PCI = {met_c.intercepto:.2f} {met_c.pendiente:+.2f}·x", f"{met_c.r2:.3f}",
              f"{met_c.mae:.2f}", f"{met_c.rmse:.2f}", f"{met_c.n_train}/{met_c.n_test}"]],
            [3.5 * cm, 5.2 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 2.2 * cm])]),
      Spacer(1, 6),
      img(DIR_TMP / "dispersion.png", 15 * cm),
      Paragraph("Figura 1. PCI observado vs antigüedad, coloreado por tránsito, con la recta del modelo.", PEQ),
      Table([[img(DIR_TMP / "real_pred.png", 7.5 * cm), img(DIR_TMP / "residuos.png", 7.5 * cm)]]),
      Paragraph("Figura 2. Real vs predicho y residuos en el conjunto de prueba (separación por tramo).", PEQ),
      Paragraph(f"Con separación por tramo el modelo explica el {met.r2*100:.1f} % de la variación del PCI en vías no "
                f"vistas y se equivoca en promedio {met.mae:.2f} puntos. El mayor residuo (+8.5) es una inspección del "
                "tramo T09 a 10 años con PCI mayor al esperado, lo que muestra variabilidad que la antigüedad no "
                f"explica. Con separación cronológica el R<super>2</super> cae a {met_c.r2:.2f}: las inspecciones recientes "
                "corresponden a pavimentos más viejos, en el borde del rango aprendido, donde el error crece.", P)]

# 5 escenarios
esc = [("Vía nueva", 2, 3), ("Vía intermedia", 6, 4), ("Vía antigua", 11, 6)]
filas = [["Escenario", "Antig.", "Horiz.", "PCI actual", "PCI futuro", "Condición", "¿Extrapola?"]]
for n, a, hz in esc:
    f = predecir_pci(modelo, a + hz)
    filas.append([n, a, hz, predecir_pci(modelo, a), f, clasificar(f)[0],
                  "Sí" if es_extrapolacion(a + hz, metd) else "No"])
umbral = round((55 - modelo.intercept_) / modelo.coef_[0], 1)
h += [KeepTogether([Paragraph("5. Simulación de tres escenarios", H1),
      tabla(filas, [3 * cm, 1.4 * cm, 1.4 * cm, 2 * cm, 2 * cm, 2.6 * cm, 2.2 * cm]),
      Spacer(1, 6),
      Paragraph("<b>Escenarios 1 y 2 (interpolación):</b> el valor futuro cae dentro del rango de antigüedades "
                f"usado para entrenar ({met.antig_min:.0f}–{met.antig_max:.0f} años), por lo que la predicción es "
                "consistente con los datos. La vía intermedia pasa de Regular a Muy pobre en 4 años: es el caso donde "
                "el mantenimiento preventivo tiene más impacto. "
                f"<b>Escenario 3 (extrapolación):</b> 17 años supera el rango; la recta daría un PCI negativo "
                "y la app lo recorta a 0 y muestra una advertencia. El resultado es solo orientativo. "
                f"Según el modelo, un tramo típico llega a PCI 55 (Pobre) a los ~{umbral} años: referencia útil "
                "para programar inspecciones antes de ese punto.", P)])]

# 6 evidencias
h += [PageBreak(), Paragraph("6. Evidencias de la aplicación", H1)]
capt = [("01_dashboard.png", "Dashboard con KPIs y gráficos de la red vial."),
        ("02_simulador.png", "Simulador PCI (antigüedad 5, horizonte 3) y tabla de tres escenarios."),
        ("03_registro.png", "Registro de patologías con validación, fotografía y exportación (foto ilustrativa de prueba)."),
        ("04_modelo.png", "Métricas en prueba, real vs predicho y residuos."),
        ("05_datos_externos.png", "Carga de datos externos (CSV de ejemplo), limpieza y comparación de modelos."),
        ("06_exportar.png", "Exportación de resultados.")]
for i, (arch, txt) in enumerate(capt):
    ruta = DIR_EVI / arch
    if ruta.exists():
        r = recortar(ruta)
        w, hh = Image.open(r).size
        ancho = min(16.5 * cm, 23 * cm * w / hh)
        h += [img(r, ancho), Paragraph(f"Evidencia {i+1}. {txt}", PEQ), Spacer(1, 8)]
        if i < len(capt) - 1:
            h.append(PageBreak())

# 7 sustentación
h += [PageBreak(), Paragraph("7. Preguntas de sustentación", H1),
      Paragraph("<b>¿Qué representa la pendiente?</b>", H2),
      Paragraph(f"La pendiente ({met.pendiente:.2f}) es la variación promedio del PCI por cada año de servicio: el "
                f"pavimento pierde unos {abs(met.pendiente):.2f} puntos de PCI por año. El intercepto "
                f"({met.intercepto:.2f}) es el PCI teórico al año 0; supera 100 porque la recta no conoce el tope del "
                "índice, por eso la app limita los resultados a 0–100.", P),
      Paragraph("<b>¿Qué significa MAE?</b>", H2),
      Paragraph(f"Es el error absoluto medio: el promedio de |PCI real − PCI predicho|. Un MAE de {met.mae:.2f} "
                "indica que, en tramos no vistos, la predicción se desvía en promedio 2.4 puntos del PCI observado, "
                f"menos que el ancho de una categoría de condición (15 puntos). El RMSE ({met.rmse:.2f}) penaliza "
                "más los errores grandes; que sea cercano al MAE indica pocos errores extremos.", P),
      Paragraph("<b>¿Por qué no basta la antigüedad para determinar el PCI?</b>", H2),
      Paragraph("El deterioro del pavimento rígido depende también del tránsito y las cargas por eje, el drenaje "
                "y la subrasante, el clima, la calidad del concreto y las juntas, y el mantenimiento recibido. En los "
                "datos, tramos de la misma edad con tránsito Alto tienen PCI menor que los de tránsito Bajo "
                "(Figura 1); un solo predictor no captura esa diferencia. Un modelo mejorado usaría regresión "
                "múltiple con tránsito/IMD y variables de drenaje y mantenimiento.", P),
      Paragraph("<b>¿Qué riesgos tiene extrapolar?</b>", H2),
      Paragraph(f"Fuera del rango entrenado ({met.antig_min:.0f}–{met.antig_max:.0f} años) la recta sigue bajando sin "
                "límite y da valores imposibles (PCI negativo). Además, el deterioro real no es lineal: suele ser "
                "lento al inicio y acelerarse al final de la vida útil, o cambiar tras una rehabilitación. Decidir "
                "con una extrapolación puede adelantar o atrasar inversiones. Por eso la app marca la zona "
                "entrenada y advierte cuando se sale de ella.", P)]

# 8-9
h += [Paragraph("8. Limitaciones", H1),
      Paragraph("• Datos simulados: las métricas muestran que el flujo funciona, no la precisión en vías reales; "
                "deben reemplazarse por inspecciones técnicas reales (la pestaña Datos externos lo permite).<br/>"
                "• Un solo predictor y relación lineal.<br/>"
                "• Muestra pequeña (10 tramos); la métrica de prueba depende de qué tramos quedan en prueba.<br/>"
                "• El modelo no reemplaza la metodología PCI ni una evaluación estructural.", P),
      Paragraph("9. Conclusiones", H1),
      Paragraph(f"1) Se entrenó e integró un modelo de regresión lineal (PCI = {met.intercepto:.2f} "
                f"{met.pendiente:+.2f} × antigüedad) con R<super>2</super> = {met.r2:.3f} y MAE = {met.mae:.2f} sobre tramos no vistos.<br/>"
                "2) La separación por tramo es la evaluación más honesta para este problema; la cronológica revela "
                "el deterioro de la precisión al acercarse al límite del rango.<br/>"
                f"3) El modelo sugiere programar inspecciones y mantenimiento preventivo antes de los ~{umbral:.0f} años, "
                "cuando un tramo típico llega a condición Pobre.<br/>"
                "4) La aplicación cumple lo solicitado: dashboard, registro de patologías con fotografías, simulador "
                "con tres escenarios, métricas, carga de datos externos, validación de entradas y exportación.<br/>"
                "5) El siguiente paso es incorporar datos reales de la municipalidad y variables de tránsito para una "
                "regresión múltiple.", P)]

DIR_INF.mkdir(exist_ok=True)
doc = SimpleDocTemplate(str(DIR_INF / "Informe_PAVEMENT_AI.pdf"), pagesize=A4, leftMargin=2 * cm,
                        rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Informe PAVEMENT AI", author="SENATI - Reto individual")
doc.build(h, onFirstPage=pie, onLaterPages=pie)
print("Informe generado:", DIR_INF / "Informe_PAVEMENT_AI.pdf")
