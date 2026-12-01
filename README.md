# 🌽 AgroGuard

**Clasificación del nivel de riego en hojas de maíz con Orange Data Mining**

---

## ¿De qué trata?

AgroGuard clasifica imágenes de hojas de maíz en tres niveles de riego: **estrés hídrico**, **riego reducido** y **riego adecuado**. En Orange, cada imagen se convierte en 1000 variables con la red SqueezeNet y después se comparan cinco modelos de clasificación. El mejor modelo se guardó y se usa en una plataforma web hecha en Python, donde se suben fotos de hojas y se ve el resultado.

Dataset: *A maize leaf image dataset with three water treatment levels* (Zhuang, 2019), Mendeley Data, https://doi.org/10.17632/w77b87fvct.1. Son 15 645 imágenes de 48 × 48 píxeles (9580 de entrenamiento y 6065 de prueba).

## Resultados

| Modelo | Validación cruzada (5 pliegues) | Conjunto de prueba (6065 imágenes) |
|---|---|---|
| Regresión logística | 0,870 | 0,771 |
| kNN | 0,823 | 0,681 |
| Red neuronal | 0,886 | 0,771 |
| **Red neuronal ajustada (α = 0,1)** | **0,888** | **0,760** |
| Random Forest | 0,803 | 0,693 |

La línea base en prueba (responder siempre la clase más frecuente) es 0,370. La validación cruzada da valores más altos que la prueba, probablemente porque el dataset tiene varios recortes de las mismas fotografías; por eso el valor de referencia es el del conjunto de prueba. El modelo casi no confunde estrés hídrico con riego adecuado (solo 5 de 6065 imágenes); la mayoría de errores son con la clase intermedia de riego reducido.

## Archivos

| Archivo | Contenido |
|---|---|
| `AgroGuard_workflow.ows` | Flujo final de Orange: cinco modelos, validación cruzada, evaluación con el conjunto de prueba, Predictions y Save Model |
| `Maiz 2.zip` | Dataset en PNG, con las carpetas `entrenamiento/` y `prueba/` y una subcarpeta por clase |
| `AgroGuard_NeuralNetwork_ajustada.pkcls` | Modelo final (red neuronal ajustada), guardado con Save Model |
| `agroguard_app.py` | Plataforma AgroGuard (aplicación web local con Streamlit) |
| `AgroGuard_referencia.npz` | Embeddings de las imágenes de entrenamiento; la plataforma los usa para saber si una foto se parece a ellas |
| `agroguard_predecir.py` | Versión en consola del programa (guarda las predicciones en un CSV) |
| `auditoria_dataset.py` | Script que cuenta las imágenes y busca duplicados entre entrenamiento y prueba |

## Cómo ejecutar el flujo en Orange

1. Instalar Orange Data Mining (3.40 o superior) y el complemento **Image Analytics** desde *Options → Add-ons*.
2. Descomprimir `Maiz 2.zip`.
3. Abrir `AgroGuard_workflow.ows`. Si Orange no encuentra las imágenes, abrir los dos widgets *Import Images* y elegir las carpetas `entrenamiento` y `prueba`.
4. Revisar los resultados en *Test and Score* y *Confusion Matrix*.

## Cómo abrir la plataforma AgroGuard
 
### Qué se necesita
 
- **Python 3.10 o superior** (por ejemplo, con Anaconda) e **internet** para instalar las librerías la primera vez.
- Estos archivos juntos en la misma carpeta: `agroguard_app.py`, `AgroGuard_NeuralNetwork_ajustada.pkcls`, `AgroGuard_referencia.npz` y la carpeta `.streamlit`. Si se descarga el repositorio con **Code → Download ZIP**, ya vienen todos.
- Para la pestaña *Evaluar una carpeta*, descomprimir `Maiz 2.zip`.
### Paso 1. Abrir una terminal en la carpeta del proyecto
 
**Windows** (Símbolo del sistema o Anaconda Prompt). Usar `/d` para que también cambie de disco (por ejemplo, de `G:` a `C:`):
 
```bat
cd /d C:\Users\TU_USUARIO\Desktop\AgroGuard-main
```
 
**Mac** (Terminal):
 
```bash
cd ~/Desktop/AgroGuard-main
```
 
La terminal debe mostrar la carpeta del proyecto antes de seguir.
 
### Paso 2. Instalar las librerías (solo la primera vez)
 
```bash
python -m pip install --user -r requirements.txt
```
 
Esto instala Orange, el complemento Image Analytics, Streamlit y PyQt5. Puede tardar unos minutos. Los avisos en amarillo (por ejemplo, `WARNING: ... is not on PATH`) son normales; lo importante es que al final diga `Successfully installed`.
 
### Paso 3. Abrir la plataforma
 
```bash
python -m streamlit run agroguard_app.py
```
 
Se abre sola en el navegador (http://localhost:8501). Para cerrarla, presionar **Ctrl + C** en la terminal, y tiene tres pestañas:

- **Analizar hojas:** se suben fotos y se ve el nivel de riego, la confianza y las probabilidades de cada clase. Las fotos grandes se dividen en recortes de 48 × 48 como los del dataset, y si una foto no se parece a las hojas del entrenamiento aparece un aviso en lugar de un resultado.
- **Evaluar una carpeta:** con la ruta de `Maiz 2/prueba` calcula la exactitud y la matriz de confusión. Da el mismo resultado que Orange (4609 de 6065 aciertos, 76,0 %).
- **Sobre el modelo:** resume los resultados obtenidos en Orange.

## Limitaciones

- Las imágenes son de baja resolución (48 × 48), de un solo experimento y de hojas en etapa temprana del cultivo.
- La plataforma asume que la foto es de maíz: no reconoce la especie de la planta.
- Todavía no se ha probado con fotos tomadas con celular en campo.
