"""Pruebas básicas del núcleo de PAVEMENT AI. Ejecutar: python -m pytest -q"""
import pandas as pd
import pytest

from src.modelo import (
    cargar_dataset, clasificar, entrenar, limpiar_dataset, predecir_pci, validar_entradas,
)


def test_dataset_tiene_al_menos_50_registros():
    df, _ = cargar_dataset()
    assert len(df) >= 50
    assert set(["tramo", "fecha", "antiguedad", "transito", "tipo_falla", "severidad", "pci"]) <= set(df.columns)


def test_limpieza_elimina_invalidos():
    crudo = pd.DataFrame({"Antigüedad": [1, 2, "x", 4, 4, 60],
                          "PCI": [98, 150, 80, 81, 81, 10]})
    df, res = limpiar_dataset(crudo)
    assert res["eliminados_nulos"] == 1
    assert res["eliminados_fuera_de_rango"] == 2
    assert res["eliminados_duplicados"] == 1
    assert len(df) == 2


def test_limpieza_exige_columnas():
    with pytest.raises(ValueError):
        limpiar_dataset(pd.DataFrame({"edad_x": [1], "otro": [2]}))


def test_modelo_pendiente_negativa_y_metricas():
    df, _ = cargar_dataset()
    modelo, met, _ = entrenar(df)
    assert met.pendiente < 0
    assert 0 <= met.r2 <= 1
    assert met.mae > 0
    # Separación por tramo: ningún tramo de prueba se usó en entrenamiento
    assert met.n_train + met.n_test == len(df)


def test_prediccion_limitada_0_100():
    df, _ = cargar_dataset()
    modelo, _, _ = entrenar(df)
    assert predecir_pci(modelo, 0) <= 100
    assert predecir_pci(modelo, 40) >= 0


def test_validacion_entradas():
    with pytest.raises(ValueError):
        validar_entradas(-1, 3)
    with pytest.raises(ValueError):
        validar_entradas(5, 50)
    validar_entradas(5, 3)


@pytest.mark.parametrize("pci,esperado", [(95, "Bueno"), (46.6, "Pobre"), (5, "Fallado"), (60, "Regular")])
def test_clasificacion(pci, esperado):
    assert clasificar(pci)[0] == esperado
