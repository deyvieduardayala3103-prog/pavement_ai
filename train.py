"""
Entrena el modelo de regresión lineal PCI ~ antigüedad y guarda el modelo
y sus métricas en la carpeta models/.

Uso:
    python train.py                    # separación por tramo (por defecto)
    python train.py --split cronologico
    python train.py --csv data/mis_datos.csv
"""
import argparse

from src.modelo import RUTA_DATASET, cargar_dataset, entrenar, guardar


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenamiento PAVEMENT AI")
    parser.add_argument("--csv", default=str(RUTA_DATASET), help="Ruta del CSV de inspecciones")
    parser.add_argument("--split", choices=["tramo", "cronologico"], default="tramo")
    args = parser.parse_args()

    df, resumen = cargar_dataset(args.csv)
    print("Limpieza:", resumen)

    modelo, met, resultados = entrenar(df, args.split)
    guardar(modelo, met)

    print(f"\nModelo: PCI = {met.intercepto:.2f} {met.pendiente:+.2f} x antigüedad")
    print(f"Entrenamiento: {met.n_train} | Prueba: {met.n_test} (tramos {met.tramos_test})")
    print(f"R²   = {met.r2:.4f}")
    print(f"MAE  = {met.mae:.3f} puntos PCI")
    print(f"RMSE = {met.rmse:.3f} puntos PCI")
    print("\nPredicciones en prueba:")
    print(resultados[["tramo", "antiguedad", "pci", "pci_predicho", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()
