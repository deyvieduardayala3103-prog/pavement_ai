# PAVEMENT AI

**Predicción del deterioro del pavimento rígido mediante regresión lineal**
SENATI · Inteligencia Artificial · Reto individual (20 puntos) · Huánuco, Perú

Aplicación web en Streamlit que registra patologías del pavimento de concreto y estima el
Índice de Condición del Pavimento (PCI) a partir de la antigüedad, con un modelo
`LinearRegression` de scikit-learn entrenado, evaluado e integrado en la interfaz.

> ⚠️ **Todos los datos incluidos son SIMULADOS (ficticios)** y están marcados con
> `origen = SIMULADO`. El PCI observado debe provenir de una evaluación técnica; el modelo no
> reemplaza la metodología PCI (ASTM D6433) ni una inspección estructural.

## Funcionalidades

| Pestaña | Qué hace |
|---|---|
| 📊 Dashboard | KPIs de la red, PCI vs antigüedad con la recta del modelo, última condición por tramo, fallas por severidad, evolución del PCI |
| 🔮 Simulador PCI | Antigüedad actual + horizonte → PCI actual, PCI futuro y condición; aviso de extrapolación; tres escenarios |
| 📝 Registro de patologías | Formulario validado (tramo, fecha, tipo, severidad, área, PCI observado, fotografía); filtros, gráfico, galería y exportación |
| 🧠 Modelo y métricas | R², MAE, RMSE en prueba; real vs predicho; residuos; reentrenamiento por tramo o cronológico; interpretación |
| 📂 Datos externos | Carga de CSV/XLSX con inspecciones reales, limpieza automática, entrenamiento comparativo y activación del nuevo modelo |
| ⬇️ Exportar | Dataset, métricas (JSON), predicciones, registros y escenarios en CSV |

## Instalación y ejecución

```bash
python -m pip install -r requirements.txt
python train.py                  # entrena y guarda models/modelo_pci.joblib + metricas.json
python -m streamlit run app.py   # abre http://localhost:8501
```

Opcional:

```bash
python scripts/generar_datos.py        # regenera el dataset simulado (semilla 42)
python train.py --split cronologico    # separación cronológica
python train.py --csv data/otro.csv    # entrenar con otro archivo
python -m pytest -q                    # 10 pruebas automáticas
```

Si el archivo del modelo falta o se guardó con otra versión de scikit-learn, la app lo
reentrena automáticamente al iniciar.

## Estructura

```
pavement_ai/
├── app.py                         # interfaz Streamlit
├── train.py                       # entrenamiento por consola
├── src/modelo.py                  # limpieza, split, entrenamiento, métricas, predicción
├── scripts/generar_datos.py       # generador del dataset simulado
├── data/
│   ├── inspecciones_simuladas.csv # 60 inspecciones SIMULADAS (10 tramos x 6)
│   ├── pavimento_simulado.csv     # 10 registros de ejemplo del enunciado
│   └── ejemplo_datos_externos.csv # archivo de prueba para la pestaña Datos externos
├── models/                        # modelo_pci.joblib y metricas.json
├── tests/test_modelo.py
├── evidencias/                    # capturas de la app
├── informe/Informe_PAVEMENT_AI.pdf
├── .streamlit/config.toml
└── requirements.txt
```

## Datos

`inspecciones_simuladas.csv` tiene 60 registros con: `id_inspeccion, tramo, nombre_tramo, fecha,
antiguedad, transito, imd, tipo_falla, severidad, pci, origen`. Se generaron con la tendencia del
ejemplo del reto (PCI ≈ 111 − 8 × antigüedad), un factor de tránsito (Bajo 0.85, Medio 1.00,
Alto 1.15) y ruido normal (σ = 3).

**Datos externos:** columnas obligatorias `antiguedad` y `pci`; se reconocen alias
(`Antigüedad`, `edad`, `PCI observado`…). La limpieza elimina nulos, valores fuera de rango
(PCI 0–100, antigüedad 0–50) y duplicados. Se puede combinar con el dataset simulado o usar solo.

## Resultados (separación por tramo: T02 y T09 en prueba)

| Métrica | Valor |
|---|---|
| Ecuación | PCI = 113.33 − 8.37 × antigüedad |
| R² | 0.977 |
| MAE | 2.37 puntos PCI |
| RMSE | 3.13 puntos PCI |

Con separación cronológica (las 12 inspecciones más recientes a prueba) el R² baja a 0.71 y el
MAE sube a 8.87, porque esas inspecciones corresponden a pavimentos más antiguos, en el borde
del rango aprendido.

## Seguridad y validación

- Entradas numéricas con rangos (antigüedad 0–50, horizonte 0–20, área 0–5000 m²).
- Predicción limitada a 0–100 y aviso cuando hay extrapolación.
- Fotos: máx. 5 MB, verificadas con Pillow, re-codificadas a JPG y guardadas con nombre aleatorio.
- Textos: se eliminan caracteres de control y se limita el largo; código de tramo alfanumérico.
- Archivos externos: máx. 10 MB, solo CSV/XLSX, mensajes de error claros.
