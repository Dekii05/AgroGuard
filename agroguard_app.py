"""
AgroGuard - Plataforma de detección del nivel de riego en hojas de maíz
Inteligencia Artificial Aplicada 2026-2 - Universidad de Lima

Usa el modelo entrenado en Orange (AgroGuard_NeuralNetwork_ajustada.pkcls) con el mismo
proceso del flujo: imagen -> Image Embedding (SqueezeNet) -> red neuronal -> predicción.

Cómo abrirla:
    pip install orange3 orange3-imageanalytics streamlit
    streamlit run agroguard_app.py

Se abre sola en el navegador (http://localhost:8501).
"""
import os
import io
import pickle
import tempfile
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _parchar_anyqt():
    """Evita un error de AnyQt con algunas instalaciones de PyQt6 (por ejemplo, Anaconda en macOS).

    AnyQt aplica unos "arreglos" a PyQt6 al importar QtGui. Uno de ellos busca la librería
    de Qt en el disco y falla si no la encuentra. La plataforma no usa esa parte de Qt,
    así que si un arreglo falla simplemente se omite.
    """
    try:
        from AnyQt import _fixes
    except Exception:
        return

    def seguro(arreglo):
        def envoltura(namespace):
            try:
                arreglo(namespace)
            except Exception:
                pass
        return envoltura

    for api, lista in _fixes.GLOBAL_FIXES.items():
        _fixes.GLOBAL_FIXES[api] = [seguro(f) for f in lista]


_parchar_anyqt()

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from PIL import Image

CARPETA = os.path.dirname(os.path.abspath(__file__))
MODELO = os.path.join(CARPETA, "AgroGuard_NeuralNetwork_ajustada.pkcls")
EXTENSIONES = ("png", "jpg", "jpeg", "bmp", "tif", "tiff")
REFERENCIA = os.path.join(CARPETA, "AgroGuard_referencia.npz")

# Parámetros para fotos que no tienen el formato del dataset
UMBRAL_DISTANCIA = 0.05   # la imagen de prueba más rara del dataset está a 0,043 de su vecina de entrenamiento
MIN_VERDE = 0.12          # un recorte debe tener al menos 12 % de píxeles verdes (hoja)
RECORTES_POR_LADO = 5     # el lado corto de la foto se divide en 5 recortes
LADO_DIRECTO = 96         # imágenes de hasta 96 px por lado se analizan enteras (como las del dataset)

# Información de cada clase: nombre, color y mensaje para el usuario
CLASES = {
    "0_estres_hidrico": {
        "nombre": "Estrés hídrico", "color": "#d64545", "fondo": "#fdecec", "icono": "🔴",
        "mensaje": "La hoja muestra señales de estrés hídrico. Se recomienda revisar el riego de esta planta.",
    },
    "1_riego_reducido": {
        "nombre": "Riego reducido", "color": "#d98b00", "fondo": "#fff5e0", "icono": "🟠",
        "mensaje": "La hoja se parece a las plantas con riego reducido. Conviene revisar el riego.",
    },
    "2_riego_adecuado": {
        "nombre": "Riego adecuado", "color": "#2e8b57", "fondo": "#e8f5ee", "icono": "🟢",
        "mensaje": "La hoja se parece a las plantas bien regadas.",
    },
}

# Resultados obtenidos en Orange (ver informe, Tabla 6 y Figura 7)
METRICAS = pd.DataFrame({
    "Modelo": ["Regresión logística", "kNN", "Red neuronal", "Red neuronal ajustada", "Random Forest"],
    "Validación cruzada": [0.870, 0.823, 0.886, 0.888, 0.803],
    "Prueba (6065 imágenes)": [0.771, 0.681, 0.771, 0.760, 0.693],
})
MATRIZ_PRUEBA = [[1806, 435, 4], [107, 1148, 336], [1, 573, 1655]]

st.set_page_config(page_title="AgroGuard", page_icon="🌽", layout="wide")

st.markdown("""
<style>
    .block-container {padding-top: 1.6rem;}
    .hero {background: linear-gradient(120deg, #1f6f43 0%, #3a9d5d 60%, #8cc63f 100%);
           border-radius: 18px; padding: 26px 32px; color: white; margin-bottom: 18px;}
    .hero h1 {margin: 0; font-size: 2.3rem; color: white;}
    .hero p {margin: 6px 0 0 0; font-size: 1.05rem; opacity: .95;}
    .tarjeta {border-radius: 14px; padding: 14px 16px; margin-bottom: 8px; border: 1px solid #e6e6e6;}
    .etiqueta {display: inline-block; padding: 4px 12px; border-radius: 999px; color: white;
               font-weight: 600; font-size: .95rem;}
    .kpi {background: #f6faf7; border: 1px solid #d9eadf; border-radius: 14px; padding: 14px; text-align: center;}
    .kpi .valor {font-size: 1.7rem; font-weight: 700; color: #1f6f43;}
    .kpi .texto {font-size: .85rem; color: #555;}
    .pie {color: #888; font-size: .8rem; text-align: center; margin-top: 30px;}
    div.stButton > button[kind="primary"], div.stDownloadButton > button {background:#2e8b57; border-color:#2e8b57; color:white;}
    div.stButton > button[kind="primary"]:hover, div.stDownloadButton > button:hover {background:#256f46; border-color:#256f46; color:white;}
    button[data-baseweb="tab"][aria-selected="true"] p {color:#1f6f43; font-weight:600;}
    div[data-baseweb="tab-highlight"] {background-color:#2e8b57 !important;}
    .stTabs [data-baseweb="tab"][aria-selected="true"], .stTabs [data-baseweb="tab"][aria-selected="true"] * {color:#1f6f43 !important;}
    button[data-baseweb="tab"] p {font-size:1rem;}
    [data-testid="stToolbar"] {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Cargando el modelo de Orange...")
def cargar_modelo():
    from orangecontrib.imageanalytics.image_embedder import ImageEmbedder
    with open(MODELO, "rb") as f:
        modelo = pickle.load(f)
    return modelo, ImageEmbedder(model="squeezenet")


def predecir_carpeta(carpeta):
    """Clasifica todas las imágenes de una carpeta, igual que el flujo de Orange."""
    from orangecontrib.imageanalytics.import_images import ImportImages
    modelo, embedder = cargar_modelo()
    datos, _ = ImportImages()(carpeta)
    if datos is None or len(datos) == 0:
        return None
    res = embedder(datos, col="image")
    emb = res[0] if isinstance(res, tuple) else res
    pred, prob = modelo(emb, modelo.ValueProbs)
    clases = list(modelo.domain.class_var.values)
    origen = emb.domain["image"].attributes.get("origin", carpeta)
    rutas = [r if os.path.isabs(r) else os.path.join(origen, r) for r in emb.get_column("image")]
    tabla = pd.DataFrame({
        "imagen": emb.get_column("image name"),
        "ruta": rutas,
        "prediccion": [clases[int(p)] for p in pred],
    })
    for k, c in enumerate(clases):
        tabla[f"prob_{c}"] = prob[:, k]
    cv = emb.domain.class_var
    if cv is not None and list(cv.values) == clases:
        tabla["clase_real"] = [clases[int(y)] for y in emb.Y]
    ref = cargar_referencia()
    if ref is not None:
        tabla["distancia"] = distancia_al_entrenamiento(emb.X, ref)
    return tabla


@st.cache_resource(show_spinner=False)
def cargar_referencia():
    """Embeddings de las 9580 imágenes de entrenamiento (para saber si una imagen se parece a ellas)."""
    if not os.path.exists(REFERENCIA):
        return None
    ref = np.load(REFERENCIA)["emb"].astype(np.float32)
    return ref / np.linalg.norm(ref, axis=1, keepdims=True)


def distancia_al_entrenamiento(X, ref):
    """Distancia coseno de cada imagen a la imagen de entrenamiento más parecida (0 = idéntica)."""
    X = np.asarray(X, dtype=np.float32)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    salida = []
    for i in range(0, len(X), 500):
        salida.append(1 - (X[i:i + 500] @ ref.T).max(axis=1))
    return np.concatenate(salida)


def fraccion_verde(img):
    a = np.asarray(img.convert("RGB"), dtype=float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return float(((g > r + 8) & (g > b + 8)).mean())


def recortar(img):
    """Divide una foto grande en recortes cuadrados de 48 x 48, como las imágenes del dataset."""
    w, h = img.size
    lado = max(min(w, h) // RECORTES_POR_LADO, 1)
    nx, ny = w // lado, h // lado
    x0, y0 = (w - nx * lado) // 2, (h - ny * lado) // 2
    recortes = []
    for j in range(ny):
        for i in range(nx):
            caja = (x0 + i * lado, y0 + j * lado, x0 + (i + 1) * lado, y0 + (j + 1) * lado)
            recortes.append((caja, img.crop(caja).resize((48, 48), Image.LANCZOS)))
    return recortes


def analizar_fotos(rutas, carpeta_tmp):
    """Analiza fotos sueltas. Las fotos grandes se dividen en recortes y se combinan los resultados."""
    from Orange.data import Domain, StringVariable, Table
    modelo, embedder = cargar_modelo()
    ref = cargar_referencia()
    clases = list(modelo.domain.class_var.values)

    # 1. Preparar las piezas que se van a clasificar
    piezas = []   # (índice de foto, caja o None, ruta del archivo, fracción verde)
    info = []
    for k, ruta in enumerate(rutas):
        img = Image.open(ruta).convert("RGB")
        if max(img.size) <= LADO_DIRECTO:
            piezas.append((k, None, ruta, None))
            info.append({"modo": "directa", "tamano": img.size})
        else:
            for n, (caja, rec) in enumerate(recortar(img)):
                p = os.path.join(carpeta_tmp, f"recorte_{k:03d}_{n:03d}.png")
                rec.save(p)
                piezas.append((k, caja, p, fraccion_verde(rec)))
            info.append({"modo": "recortes", "tamano": img.size})

    # 2. Embeddings con SqueezeNet (igual que Image Embedding) y predicción
    var = StringVariable("image")
    var.attributes["type"] = "image"
    tabla_img = Table.from_numpy(Domain([], metas=[var]), np.empty((len(piezas), 0)),
                                 metas=np.array([p[2] for p in piezas], dtype=object).reshape(-1, 1))
    res = embedder(tabla_img, col="image")
    emb = res[0] if isinstance(res, tuple) else res
    _, prob = modelo(emb, modelo.ValueProbs)
    pos = {r: i for i, r in enumerate(emb.get_column("image"))}
    dist = distancia_al_entrenamiento(emb.X, ref) if ref is not None else np.zeros(len(emb))

    # 3. Combinar los resultados de cada foto
    filas = []
    for k, ruta in enumerate(rutas):
        mias = [p for p in piezas if p[0] == k and p[2] in pos]
        cajas, validas = [], []
        for _, caja, p, verde in mias:
            i = pos[p]
            parecida = dist[i] < UMBRAL_DISTANCIA and (verde is None or verde >= MIN_VERDE)
            cajas.append((caja, clases[int(prob[i].argmax())] if parecida else None))
            if parecida:
                validas.append(i)
        total = len(mias)
        minimo = 1 if info[k]["modo"] == "directa" else max(3, int(np.ceil(0.15 * total)))
        fila = {"imagen": os.path.basename(ruta), "ruta": ruta, "modo": info[k]["modo"],
                "recortes_validos": len(validas), "recortes_totales": total,
                "distancia": float(min(dist[pos[p[2]]] for p in mias)) if mias else np.nan,
                "cajas": cajas}
        if len(validas) >= minimo:
            media = prob[validas].mean(axis=0)
            fila["prediccion"] = clases[int(media.argmax())]
            for j, c in enumerate(clases):
                fila[f"prob_{c}"] = float(media[j])
        else:
            fila["prediccion"] = "desconocida"
            for c in clases:
                fila[f"prob_{c}"] = np.nan
        filas.append(fila)
    return pd.DataFrame(filas)


def imagen_con_recortes(ruta, cajas, lado=320):
    """Dibuja sobre la foto los recortes usados (con el color de su clase) y oscurece los descartados."""
    from PIL import ImageDraw
    img = Image.open(ruta).convert("RGB")
    if cajas and cajas[0][0] is not None:
        capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dib = ImageDraw.Draw(capa)
        grosor = max(2, min(img.size) // 150)
        for caja, clase in cajas:
            if clase is None:
                dib.rectangle(caja, fill=(255, 255, 255, 150))
            else:
                color = CLASES[clase]["color"]
                rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
                dib.rectangle(caja, outline=rgb + (255,), width=grosor)
        img = Image.alpha_composite(img.convert("RGBA"), capa).convert("RGB")
    img.thumbnail((lado, lado), Image.LANCZOS)
    lienzo = Image.new("RGB", (lado, lado), (246, 250, 247))
    lienzo.paste(img, ((lado - img.width) // 2, (lado - img.height) // 2))
    return lienzo


def porcentaje(x):
    return f"{100 * x:.1f} %".replace(".", ",")


def grafico_probabilidades(fila):
    datos = pd.DataFrame({
        "Clase": [CLASES[c]["nombre"] for c in CLASES],
        "Probabilidad": [fila[f"prob_{c}"] for c in CLASES],
        "color": [CLASES[c]["color"] for c in CLASES],
    })
    return alt.Chart(datos).mark_bar(cornerRadiusEnd=5, height=18).encode(
        x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
        y=alt.Y("Clase:N", sort=None, title=None),
        color=alt.Color("color:N", scale=None),
        tooltip=[alt.Tooltip("Clase:N"), alt.Tooltip("Probabilidad:Q", format=".1%")],
    ).properties(height=110)


def matriz_confusion(matriz, titulo):
    nombres = [CLASES[c]["nombre"] for c in CLASES]
    filas = [{"Real": nombres[r], "Predicho": nombres[p], "Imágenes": matriz[r][p]}
             for r in range(3) for p in range(3)]
    df = pd.DataFrame(filas)
    base = alt.Chart(df).encode(
        x=alt.X("Predicho:N", sort=nombres, axis=alt.Axis(labelAngle=0, orient="top", title="Clase predicha", labelFontSize=12, labelOverlap=False, labelLimit=150)),
        y=alt.Y("Real:N", sort=nombres, axis=alt.Axis(title="Clase real", labelFontSize=12)))
    celdas = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("Imágenes:Q", scale=alt.Scale(scheme="greens"), legend=None))
    texto = base.mark_text(fontSize=15, fontWeight="bold").encode(
        text="Imágenes:Q",
        color=alt.condition(alt.datum["Imágenes"] > max(map(max, matriz)) / 2, alt.value("white"), alt.value("#222")))
    return (celdas + texto).properties(title=titulo, width=alt.Step(120), height=alt.Step(56))


AVISO = ("⚠️ Esta imagen no se parece a las hojas de maíz con las que se entrenó el modelo, "
         "por eso no se muestra un resultado.")


def mostrar_resultados(tabla, columnas=4):
    """Muestra cada imagen con su predicción en forma de tarjetas."""
    filas = [tabla.iloc[i:i + columnas] for i in range(0, len(tabla), columnas)]
    for grupo in filas:
        cols = st.columns(columnas)
        for col, (_, fila) in zip(cols, grupo.iterrows()):
            with col:
                if fila.get("modo") == "recortes":
                    st.image(imagen_con_recortes(fila["ruta"], fila["cajas"]), use_container_width=True)
                else:
                    img = Image.open(fila["ruta"]).convert("RGB")
                    st.image(img.resize((220, 220), Image.LANCZOS), use_container_width=True)
                detalle = ""
                if fila.get("modo") == "recortes":
                    detalle = (f"<div style='font-size:.8rem;color:#555'>Se usaron {fila['recortes_validos']} de "
                               f"{fila['recortes_totales']} recortes</div>")
                if fila["prediccion"] == "desconocida":
                    st.markdown(
                        "<div class='tarjeta' style='background:#f4f4f4'>"
                        "<span class='etiqueta' style='background:#7a7a7a'>⚠️ Imagen no reconocida</span>"
                        "<div style='margin-top:6px;font-size:.85rem'>No se parece a las hojas de maíz del entrenamiento.</div>"
                        f"{detalle}<div style='font-size:.8rem;color:#666'>{fila['imagen']}</div></div>",
                        unsafe_allow_html=True)
                    continue
                info = CLASES[fila["prediccion"]]
                confianza = fila[f"prob_{fila['prediccion']}"]
                st.markdown(
                    f"<div class='tarjeta' style='background:{info['fondo']}'>"
                    f"<span class='etiqueta' style='background:{info['color']}'>{info['icono']} {info['nombre']}</span>"
                    f"<div style='margin-top:6px;font-size:.9rem'>Confianza: <b>{porcentaje(confianza)}</b></div>"
                    f"{detalle}<div style='font-size:.8rem;color:#666'>{fila['imagen']}</div></div>",
                    unsafe_allow_html=True)
                st.altair_chart(grafico_probabilidades(fila), use_container_width=True)


def tabla_legible(tabla):
    t = pd.DataFrame({"Imagen": tabla["imagen"],
                      "Predicción": [CLASES[c]["icono"] + " " + CLASES[c]["nombre"] for c in tabla["prediccion"]]})
    for c in CLASES:
        t["Prob. " + CLASES[c]["nombre"].lower()] = [porcentaje(v) for v in tabla[f"prob_{c}"]]
    if "clase_real" in tabla:
        t["Clase real"] = [CLASES[c]["nombre"] for c in tabla["clase_real"]]
        t["¿Acierto?"] = ["✅" if a == b else "❌" for a, b in zip(tabla["prediccion"], tabla["clase_real"])]
    return t


def resumen(tabla):
    conteo = tabla["prediccion"].value_counts()
    desconocidas = int(conteo.get("desconocida", 0))
    cols = st.columns(5 if desconocidas else 4)
    cols[0].markdown(f"<div class='kpi'><div class='valor'>{len(tabla)}</div><div class='texto'>Imágenes analizadas</div></div>",
                     unsafe_allow_html=True)
    for col, c in zip(cols[1:4], CLASES):
        n = int(conteo.get(c, 0))
        col.markdown(f"<div class='kpi'><div class='valor' style='color:{CLASES[c]['color']}'>{n}</div>"
                     f"<div class='texto'>{CLASES[c]['icono']} {CLASES[c]['nombre']}</div></div>",
                     unsafe_allow_html=True)
    if desconocidas:
        cols[4].markdown(f"<div class='kpi'><div class='valor' style='color:#7a7a7a'>{desconocidas}</div>"
                         f"<div class='texto'>⚠️ No reconocidas</div></div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ Cabecera
st.markdown("""
<div class='hero'>
  <h1>🌽 AgroGuard</h1>
  <p>Detección del nivel de riego en hojas de maíz a partir de imágenes, con un modelo entrenado en Orange Data Mining.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🌱 Sobre AgroGuard")
    st.write("Proyecto del curso **Inteligencia Artificial Aplicada** (Universidad de Lima, 2026-2).")
    st.markdown("**Cómo funciona**")
    st.markdown("1. Se sube la foto de una hoja.\n"
                "2. Si la foto es grande, se divide en recortes de 48 × 48 píxeles, como las imágenes del dataset.\n"
                "3. SqueezeNet convierte cada recorte en 1000 números.\n"
                "4. Se descartan los recortes que no se parecen a las hojas del entrenamiento.\n"
                "5. La red neuronal entrenada en Orange predice el nivel de riego y se combinan los resultados.")
    st.markdown("**Clases**")
    for c in CLASES.values():
        st.markdown(f"{c['icono']} {c['nombre']}")
    st.markdown("**Exactitud con imágenes nuevas:** 76,0 %")
    st.caption("ODS 2: Hambre cero · ODS 6: Agua limpia y saneamiento")
    st.caption("AgroGuard asume que la foto es de maíz: no reconoce la especie de la planta.")
    if not os.path.exists(MODELO):
        st.error("No se encontró AgroGuard_NeuralNetwork_ajustada.pkcls en la carpeta del programa.")

tab1, tab2, tab3 = st.tabs(["📷 Analizar hojas", "📁 Evaluar una carpeta", "📊 Sobre el modelo"])

# ------------------------------------------------------------------ Pestaña 1
with tab1:
    st.subheader("Sube una o varias fotos de hojas de maíz")
    archivos = st.file_uploader("Formatos: PNG, JPG, BMP o TIFF", type=list(EXTENSIONES),
                                accept_multiple_files=True, label_visibility="visible")
    st.caption("Consejo: toma la foto de cerca, con la hoja ocupando casi todo el cuadro. "
               "Las fotos grandes se dividen en recortes como los del dataset; en la imagen se marcan con el color "
               "de su resultado, y los recortes descartados (fondo, objetos) se ven más claros.")
    if archivos:
        with tempfile.TemporaryDirectory() as tmp:
            rutas = []
            for n, a in enumerate(archivos):
                carpeta_foto = os.path.join(tmp, f"foto_{n:03d}")
                os.makedirs(carpeta_foto)
                ruta = os.path.join(carpeta_foto, a.name)
                with open(ruta, "wb") as f:
                    f.write(a.getbuffer())
                rutas.append(ruta)
            with st.spinner("Analizando las imágenes..."):
                try:
                    tabla = analizar_fotos(rutas, tmp)
                except Exception as e:
                    tabla = None
                    st.error(f"No se pudieron analizar las imágenes: {e}")
            if tabla is not None and len(tabla):
                resumen(tabla)
                st.write("")
                if len(tabla) == 1:
                    pred = tabla.iloc[0]["prediccion"]
                    if pred == "desconocida":
                        st.warning(AVISO)
                    else:
                        info = CLASES[pred]
                        st.markdown(f"<div class='tarjeta' style='background:{info['fondo']};border-color:{info['color']}'>"
                                    f"<b style='color:{info['color']}'>{info['icono']} {info['nombre']}</b> — {info['mensaje']}</div>",
                                    unsafe_allow_html=True)
                elif (tabla["prediccion"] == "desconocida").any():
                    st.warning("Algunas imágenes no se parecen a las hojas de maíz del entrenamiento y no tienen resultado.")
                mostrar_resultados(tabla)
                csv = tabla.drop(columns=["ruta", "cajas"]).to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Descargar resultados (CSV)", csv, "resultados_agroguard.csv", "text/csv")
    else:
        st.info("Arrastra aquí las fotos. Puedes usar las imágenes de la carpeta **Maiz 2/prueba** para probar.")

# ------------------------------------------------------------------ Pestaña 2
with tab2:
    st.subheader("Evaluar una carpeta de imágenes")
    st.write("Escribe la ruta de una carpeta. Si tiene subcarpetas por clase (como **Maiz 2/prueba**), "
             "se calcula la exactitud y la matriz de confusión.")
    ruta = st.text_input("Ruta de la carpeta", placeholder="/Users/.../Maiz 2/prueba")
    if st.button("Analizar carpeta", type="primary") and ruta:
        if not os.path.isdir(ruta):
            st.error("La carpeta no existe.")
        else:
            with st.spinner("Analizando... (con miles de imágenes puede tardar unos minutos)"):
                tabla = predecir_carpeta(ruta)
            if tabla is None:
                st.warning("No se encontraron imágenes.")
            else:
                resumen(tabla)
                if "clase_real" in tabla:
                    aciertos = (tabla["prediccion"] == tabla["clase_real"]).mean()
                    st.metric("Exactitud (CA)", porcentaje(aciertos))
                    orden = list(CLASES)
                    m = [[int(((tabla["clase_real"] == r) & (tabla["prediccion"] == p)).sum()) for p in orden] for r in orden]
                    st.altair_chart(matriz_confusion(m, "Matriz de confusión de la carpeta"))
                if "distancia" in tabla:
                    fuera = int((tabla["distancia"] >= UMBRAL_DISTANCIA).sum())
                    st.caption(f"Imágenes que no se parecen a las del entrenamiento: {fuera} de {len(tabla)}.")
                st.dataframe(tabla_legible(tabla), use_container_width=True, height=320, hide_index=True)
                csv = tabla.drop(columns=["ruta"]).to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Descargar resultados (CSV)", csv, "resultados_carpeta.csv", "text/csv")

# ------------------------------------------------------------------ Pestaña 3
with tab3:
    st.subheader("Resultados del modelo en Orange")
    k1, k2, k3, k4 = st.columns(4)
    for col, valor, texto in [(k1, "88,8 %", "Exactitud con validación cruzada"),
                              (k2, "76,0 %", "Exactitud con imágenes nuevas"),
                              (k3, "37,0 %", "Línea base (prueba)"),
                              (k4, "5", "Confusiones entre estrés y riego adecuado")]:
        col.markdown(f"<div class='kpi'><div class='valor'>{valor}</div><div class='texto'>{texto}</div></div>",
                     unsafe_allow_html=True)
    st.write("")
    izq, der = st.columns([1.2, 1])
    with izq:
        largo = METRICAS.melt("Modelo", var_name="Evaluación", value_name="Exactitud")
        graf = alt.Chart(largo).mark_bar(cornerRadiusEnd=4, height=13).encode(
            y=alt.Y("Modelo:N", sort=None, title=None, axis=alt.Axis(labelLimit=200, labelFontSize=12)),
            yOffset=alt.YOffset("Evaluación:N", sort=["Validación cruzada", "Prueba (6065 imágenes)"]),
            x=alt.X("Exactitud:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title="Exactitud")),
            color=alt.Color("Evaluación:N", scale=alt.Scale(domain=["Validación cruzada", "Prueba (6065 imágenes)"],
                                                           range=["#f08c4a", "#3b6ea8"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Modelo", "Evaluación", alt.Tooltip("Exactitud:Q", format=".3f")],
        ).properties(title="Exactitud de los cinco modelos", height=320)
        etiquetas = graf.mark_text(align="left", dx=3, fontSize=11).encode(
            text=alt.Text("Exactitud:Q", format=".3f"), color=alt.value("#333"))
        graf = graf + etiquetas
        st.altair_chart(graf, use_container_width=True)
    with der:
        st.altair_chart(matriz_confusion(MATRIZ_PRUEBA, "Red neuronal ajustada · 6065 imágenes de prueba"))
    st.markdown("**Datos:** 15 645 imágenes de hojas de maíz de 48 × 48 píxeles (Zhuang, 2019), "
                "9580 de entrenamiento y 6065 de prueba.  \n"
                "**Modelo:** SqueezeNet + red neuronal (100 neuronas, α = 0,1) entrenada en Orange.  \n"
                "**Limitación:** las imágenes son de hojas tomadas desde el suelo y de baja resolución; "
                "la validación cruzada sobrestima el desempeño, por eso el valor de referencia es el de prueba.")

st.markdown("<div class='pie'>AgroGuard · Inteligencia Artificial Aplicada 2026-2 · Universidad de Lima</div>",
            unsafe_allow_html=True)
