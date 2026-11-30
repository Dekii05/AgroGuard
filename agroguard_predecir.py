"""
AgroGuard - Detección del nivel de riego en hojas de maíz
Inteligencia Artificial Aplicada 2026-2 - Universidad de Lima

Este programa usa el modelo entrenado en Orange (AgroGuard_NeuralNetwork_ajustada.pkcls)
para clasificar imágenes nuevas de hojas de maíz en:
    0_estres_hidrico, 1_riego_reducido o 2_riego_adecuado

Funciona igual que el flujo de Orange:
    imagen -> Image Embedding (SqueezeNet) -> 1000 variables -> red neuronal -> predicción

Uso:
    python agroguard_predecir.py <imagen o carpeta> [--modelo archivo.pkcls] [--salida resultados.csv]

Ejemplos:
    python agroguard_predecir.py hoja1.png
    python agroguard_predecir.py "Maiz 2/prueba"

Si la carpeta tiene subcarpetas con el nombre de cada clase (como la carpeta "prueba"),
el programa también calcula la exactitud y la matriz de confusión.

Requisitos: Orange 3 con el complemento Image Analytics
(o en Python: pip install orange3 orange3-imageanalytics).
"""
import argparse
import csv
import os
import sys
import pickle
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# Evita un error de AnyQt con algunas instalaciones de PyQt6 (por ejemplo, Anaconda en macOS)
try:
    from AnyQt import _fixes

    def _seguro(arreglo):
        def envoltura(namespace):
            try:
                arreglo(namespace)
            except Exception:
                pass
        return envoltura

    for _api, _lista in _fixes.GLOBAL_FIXES.items():
        _fixes.GLOBAL_FIXES[_api] = [_seguro(f) for f in _lista]
except Exception:
    pass

from Orange.data import Domain, StringVariable, Table
from orangecontrib.imageanalytics.import_images import ImportImages
from orangecontrib.imageanalytics.image_embedder import ImageEmbedder

EXTENSIONES = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif")
NOMBRES = {
    "0_estres_hidrico": "Estrés hídrico",
    "1_riego_reducido": "Riego reducido",
    "2_riego_adecuado": "Riego adecuado",
}


def cargar_imagenes(ruta):
    """Devuelve una tabla de Orange con las imágenes (igual que el widget Import Images)."""
    if os.path.isdir(ruta):
        datos, _ = ImportImages()(ruta)
        return datos
    # Si es una sola imagen, se arma una tabla con su ruta
    var = StringVariable("image")
    var.attributes["type"] = "image"
    dominio = Domain([], metas=[StringVariable("image name"), var])
    nombre = os.path.basename(ruta)
    return Table.from_list(dominio, [[nombre, os.path.abspath(ruta)]])


def main():
    carpeta_script = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="AgroGuard: clasifica hojas de maíz según su nivel de riego.")
    parser.add_argument("entrada", help="Imagen o carpeta con imágenes")
    parser.add_argument("--modelo", default=os.path.join(carpeta_script, "AgroGuard_NeuralNetwork_ajustada.pkcls"),
                        help="Modelo guardado con Save Model en Orange (.pkcls)")
    parser.add_argument("--salida", default="resultados_agroguard.csv", help="Archivo CSV con las predicciones")
    args = parser.parse_args()

    if not os.path.exists(args.entrada):
        sys.exit(f"No se encontró: {args.entrada}")
    if not os.path.exists(args.modelo):
        sys.exit(f"No se encontró el modelo: {args.modelo}")

    # 1. Cargar el modelo entrenado en Orange
    with open(args.modelo, "rb") as f:
        modelo = pickle.load(f)
    clases = list(modelo.domain.class_var.values)

    # 2. Leer las imágenes
    datos = cargar_imagenes(args.entrada)
    if datos is None or len(datos) == 0:
        sys.exit("No se encontraron imágenes.")
    print(f"Imágenes encontradas: {len(datos)}")

    # 3. Convertir cada imagen en 1000 números con SqueezeNet (el mismo embedder usado en Orange)
    print("Calculando embeddings con SqueezeNet (puede tardar unos minutos)...")
    resultado = ImageEmbedder(model="squeezenet")(datos, col="image")
    embeddings = resultado[0] if isinstance(resultado, tuple) else resultado

    # 4. Predecir con la red neuronal
    predicciones, probabilidades = modelo(embeddings, modelo.ValueProbs)

    # 5. Guardar y mostrar resultados
    nombres = embeddings.get_column("image name")
    reales = None
    cv = embeddings.domain.class_var
    if cv is not None and list(cv.values) == clases:
        reales = embeddings.Y.astype(int)

    with open(args.salida, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["imagen", "prediccion"] + [f"prob_{c}" for c in clases] + (["clase_real"] if reales is not None else []))
        for i in range(len(embeddings)):
            fila = [nombres[i], clases[int(predicciones[i])]] + [f"{p:.3f}" for p in probabilidades[i]]
            if reales is not None:
                fila.append(clases[reales[i]])
            w.writerow(fila)

    if len(embeddings) <= 20:
        for i in range(len(embeddings)):
            c = clases[int(predicciones[i])]
            print(f"  {nombres[i]}: {NOMBRES.get(c, c)} ({100 * probabilidades[i].max():.1f} %)")

    print("\nResumen de predicciones:")
    for k, c in enumerate(clases):
        n = int((predicciones == k).sum())
        print(f"  {NOMBRES.get(c, c):15s} {n:6d}")

    # 6. Si las imágenes tienen su clase (subcarpetas), se calcula la exactitud y la matriz de confusión
    if reales is not None:
        aciertos = int((predicciones.astype(int) == reales).sum())
        print(f"\nExactitud (CA): {aciertos}/{len(reales)} = {aciertos / len(reales):.3f}")
        print("\nMatriz de confusión (filas: real, columnas: predicho)")
        print(" " * 18 + "".join(f"{c[:14]:>16s}" for c in clases))
        for r, cr in enumerate(clases):
            fila = [int(((reales == r) & (predicciones.astype(int) == p)).sum()) for p in range(len(clases))]
            print(f"{cr:18s}" + "".join(f"{v:16d}" for v in fila))

    print(f"\nPredicciones guardadas en: {os.path.abspath(args.salida)}")


if __name__ == "__main__":
    main()
