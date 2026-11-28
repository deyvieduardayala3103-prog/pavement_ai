"""
Genera el dataset SIMULADO de inspecciones de pavimento rígido (PAVEMENT AI).

IMPORTANTE: todos los registros son FICTICIOS. Se generan con una semilla fija
para que el resultado sea reproducible. La tendencia base se toma del conjunto
de ejemplo del reto (PCI ~ 111 - 8 x antigüedad) y se le agrega el efecto del
tránsito y ruido de medición para que se parezca a datos de campo.

Uso:
    python scripts/generar_datos.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 42
RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "data" / "inspecciones_simuladas.csv"

# 10 tramos ficticios de vías de concreto (nombres referenciales)
TRAMOS = [
    ("T01", "Jr. Dos de Mayo - cdra. 1-3", 2014, "Alto"),
    ("T02", "Jr. Huallayco - cdra. 4-6", 2016, "Medio"),
    ("T03", "Av. Universitaria - tramo A", 2015, "Alto"),
    ("T04", "Jr. Abtao - cdra. 2-4", 2017, "Bajo"),
    ("T05", "Jr. Ayacucho - cdra. 5-7", 2013, "Medio"),
    ("T06", "Av. Alameda de la República - tramo B", 2018, "Alto"),
    ("T07", "Jr. Leoncio Prado - cdra. 1-2", 2016, "Bajo"),
    ("T08", "Jr. San Martín - cdra. 8-10", 2014, "Medio"),
    ("T09", "Av. Esteban Pavletich - tramo C", 2015, "Medio"),
    ("T10", "Jr. Constitución - cdra. 3-5", 2017, "Bajo"),
]

# Factor que acelera (o frena) el deterioro según el tránsito
FACTOR_TRANSITO = {"Bajo": 0.85, "Medio": 1.00, "Alto": 1.15}
IMD_RANGO = {"Bajo": (300, 900), "Medio": (900, 2500), "Alto": (2500, 6000)}

PATOLOGIAS = [
    "Grietas longitudinales",
    "Grietas transversales",
    "Grietas de esquina",
    "Losa dividida",
    "Despostillamiento",
    "Escalonamiento",
]


def falla_y_severidad(pci: float, rng: np.random.Generator):
    """Asigna una falla dominante y su severidad coherente con el PCI."""
    if pci >= 85:
        severidad = "Baja"
        opciones = ["Grietas longitudinales", "Grietas transversales", "Despostillamiento"]
    elif pci >= 55:
        severidad = rng.choice(["Baja", "Media"], p=[0.4, 0.6])
        opciones = ["Grietas transversales", "Despostillamiento", "Grietas de esquina", "Escalonamiento"]
    else:
        severidad = rng.choice(["Media", "Alta"], p=[0.35, 0.65])
        opciones = ["Losa dividida", "Grietas de esquina", "Escalonamiento", "Grietas transversales"]
    return rng.choice(opciones), severidad


def generar() -> pd.DataFrame:
    rng = np.random.default_rng(SEMILLA)
    filas = []
    id_insp = 1
    for codigo, nombre, anio_const, transito in TRAMOS:
        # 6 inspecciones por tramo, en años distintos entre 2019 y 2026
        anios = np.sort(rng.choice(np.arange(2019, 2027), size=6, replace=False))
        imd_base = rng.integers(*IMD_RANGO[transito])
        for anio in anios:
            mes = int(rng.integers(1, 13))
            dia = int(rng.integers(1, 28))
            antig = int(anio - anio_const)
            if antig < 1:
                antig = 1
            pci_base = 111.13 - 8.06 * antig * FACTOR_TRANSITO[transito]
            pci = float(np.clip(pci_base + rng.normal(0, 3.0), 0, 100))
            falla, sev = falla_y_severidad(pci, rng)
            filas.append(
                {
                    "id_inspeccion": f"INS-{id_insp:03d}",
                    "tramo": codigo,
                    "nombre_tramo": nombre,
                    "fecha": f"{anio}-{mes:02d}-{dia:02d}",
                    "antiguedad": antig,
                    "transito": transito,
                    "imd": int(imd_base * (1 + 0.03 * (anio - 2019))),
                    "tipo_falla": falla,
                    "severidad": sev,
                    "pci": round(pci, 1),
                    "origen": "SIMULADO",
                }
            )
            id_insp += 1
    return pd.DataFrame(filas)


if __name__ == "__main__":
    df = generar()
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SALIDA, index=False, encoding="utf-8")
    print(f"Dataset simulado generado: {SALIDA} ({len(df)} registros)")
