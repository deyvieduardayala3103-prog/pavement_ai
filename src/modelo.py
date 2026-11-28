"""
Núcleo de PAVEMENT AI: limpieza de datos, separación, entrenamiento,
evaluación y predicción del PCI con regresión lineal (scikit-learn).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATOS = RAIZ / "data"
DIR_MODELOS = RAIZ / "models"
RUTA_DATASET = DIR_DATOS / "inspecciones_simuladas.csv"
RUTA_MODELO = DIR_MODELOS / "modelo_pci.joblib"
RUTA_METRICAS = DIR_MODELOS / "metricas.json"

COLUMNAS_OBLIGATORIAS = ["antiguedad", "pci"]
ANTIG_MIN, ANTIG_MAX = 0, 50          # años válidos de entrada
HORIZONTE_MAX = 20                    # años máximos a proyectar

# Escala de condición PCI (ASTM D6433)
ESCALA_PCI = [
    (86, 100, "Bueno", "#2e7d32"),
    (71, 85, "Satisfactorio", "#7cb342"),
    (56, 70, "Regular", "#fbc02d"),
    (41, 55, "Pobre", "#fb8c00"),
    (26, 40, "Muy pobre", "#e64a19"),
    (11, 25, "Grave", "#c62828"),
    (0, 10, "Fallado", "#6d1b1b"),
]


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
def limpiar_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Normaliza columnas, convierte tipos y elimina registros inválidos.

    Devuelve el DataFrame limpio y un resumen de lo eliminado.
    """
    df = df.copy()
    df.columns = (
        df.columns.str.strip().str.lower()
        .str.replace("ü", "u").str.replace("á", "a").str.replace("é", "e")
        .str.replace("í", "i").str.replace("ó", "o").str.replace("ú", "u")
        .str.replace(" ", "_")
    )
    # Alias frecuentes en archivos externos
    alias = {"antiguedad_anios": "antiguedad", "edad": "antiguedad",
             "anios": "antiguedad", "pci_observado": "pci", "indice_pci": "pci"}
    df = df.rename(columns={k: v for k, v in alias.items() if k in df.columns})

    faltantes = [c for c in COLUMNAS_OBLIGATORIAS if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias: {', '.join(faltantes)}")

    n_inicial = len(df)
    df["antiguedad"] = pd.to_numeric(df["antiguedad"], errors="coerce")
    df["pci"] = pd.to_numeric(df["pci"], errors="coerce")
    nulos = int(df[["antiguedad", "pci"]].isna().any(axis=1).sum())
    df = df.dropna(subset=["antiguedad", "pci"])

    fuera = ~df["pci"].between(0, 100) | ~df["antiguedad"].between(ANTIG_MIN, ANTIG_MAX)
    n_fuera = int(fuera.sum())
    df = df[~fuera]

    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates()

    if "fecha" in df.columns:
        df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    if "tramo" not in df.columns:
        df["tramo"] = "SIN_TRAMO"

    resumen = {
        "registros_iniciales": n_inicial,
        "eliminados_nulos": nulos,
        "eliminados_fuera_de_rango": n_fuera,
        "eliminados_duplicados": n_dup,
        "registros_finales": len(df),
    }
    return df.reset_index(drop=True), resumen


def cargar_dataset(ruta: Path | str = RUTA_DATASET) -> tuple[pd.DataFrame, dict]:
    return limpiar_dataset(pd.read_csv(ruta))


def separar(df: pd.DataFrame, metodo: str = "tramo", test_size: float = 0.2,
            semilla: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa entrenamiento/prueba.

    - "tramo": tramos completos van a prueba (evita que el modelo vea el
      mismo tramo en ambos conjuntos).
    - "cronologico": las inspecciones más recientes van a prueba.
    """
    if metodo == "cronologico" and "fecha" in df.columns and df["fecha"].notna().all():
        df = df.sort_values("fecha")
        corte = int(len(df) * (1 - test_size))
        return df.iloc[:corte], df.iloc[corte:]
    if df["tramo"].nunique() >= 3:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=semilla)
        idx_train, idx_test = next(gss.split(df, groups=df["tramo"]))
        return df.iloc[idx_train], df.iloc[idx_test]
    # Respaldo: separación aleatoria simple
    test = df.sample(frac=test_size, random_state=semilla)
    return df.drop(test.index), test


# --------------------------------------------------------------------------
# Modelo
# --------------------------------------------------------------------------
@dataclass
class Metricas:
    r2: float
    mae: float
    rmse: float
    intercepto: float
    pendiente: float
    n_train: int
    n_test: int
    metodo_split: str
    antig_min: float
    antig_max: float
    tramos_test: list


def entrenar(df: pd.DataFrame, metodo: str = "tramo") -> tuple[LinearRegression, Metricas, pd.DataFrame]:
    if len(df) < 10:
        raise ValueError("Se necesitan al menos 10 registros válidos para entrenar.")
    train, test = separar(df, metodo)
    modelo = LinearRegression()
    modelo.fit(train[["antiguedad"]], train["pci"])

    pred = modelo.predict(test[["antiguedad"]])
    met = Metricas(
        r2=round(float(r2_score(test["pci"], pred)), 4),
        mae=round(float(mean_absolute_error(test["pci"], pred)), 3),
        rmse=round(float(np.sqrt(mean_squared_error(test["pci"], pred))), 3),
        intercepto=round(float(modelo.intercept_), 3),
        pendiente=round(float(modelo.coef_[0]), 3),
        n_train=len(train),
        n_test=len(test),
        metodo_split=metodo,
        antig_min=float(train["antiguedad"].min()),
        antig_max=float(train["antiguedad"].max()),
        tramos_test=sorted(test["tramo"].astype(str).unique().tolist()),
    )
    resultados = test.assign(pci_predicho=np.round(pred, 1),
                             error=np.round(test["pci"].values - pred, 1))
    return modelo, met, resultados


def guardar(modelo: LinearRegression, met: Metricas) -> None:
    DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, RUTA_MODELO)
    RUTA_METRICAS.write_text(json.dumps(asdict(met), indent=2, ensure_ascii=False), encoding="utf-8")


def cargar_modelo() -> tuple[LinearRegression, dict]:
    modelo = joblib.load(RUTA_MODELO)
    met = json.loads(RUTA_METRICAS.read_text(encoding="utf-8"))
    return modelo, met


# --------------------------------------------------------------------------
# Predicción
# --------------------------------------------------------------------------
def validar_entradas(antiguedad: float, horizonte: float) -> None:
    if not (ANTIG_MIN <= antiguedad <= ANTIG_MAX):
        raise ValueError(f"La antigüedad debe estar entre {ANTIG_MIN} y {ANTIG_MAX} años.")
    if not (0 <= horizonte <= HORIZONTE_MAX):
        raise ValueError(f"El horizonte debe estar entre 0 y {HORIZONTE_MAX} años.")


def predecir_pci(modelo: LinearRegression, antiguedad: float) -> float:
    """PCI estimado, limitado a 0-100 (el índice no existe fuera de ese rango)."""
    valor = float(modelo.predict(pd.DataFrame({"antiguedad": [antiguedad]}))[0])
    return round(min(max(valor, 0.0), 100.0), 1)


def clasificar(pci: float) -> tuple[str, str]:
    for minimo, maximo, nombre, color in ESCALA_PCI:
        if minimo <= round(pci) <= maximo:
            return nombre, color
    return "Fallado", "#6d1b1b"


def es_extrapolacion(antiguedad: float, met: dict) -> bool:
    return antiguedad < met["antig_min"] or antiguedad > met["antig_max"]


def anios_hasta_umbral(modelo: LinearRegression, umbral: float = 55.0) -> float | None:
    """Antigüedad a la que el modelo predice que el PCI cae al umbral."""
    m = float(modelo.coef_[0])
    if m >= 0:
        return None
    return round((umbral - float(modelo.intercept_)) / m, 1)
