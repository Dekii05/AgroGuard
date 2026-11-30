"""
AgroGuard - Auditoría del dataset de hojas de maíz.
Uso:  python auditoria_dataset.py "ruta/a/Maiz 2"
Requiere: pip install pillow numpy
Revisa: cantidad de imágenes por conjunto y clase, tamaños, duplicados exactos
y casi duplicados (dHash) entre las carpetas entrenamiento/ y prueba/.
"""
import os, sys, hashlib, collections
import numpy as np
from PIL import Image

def dhash(im):
    g = np.asarray(im.convert('L').resize((9, 8)), dtype=float)
    return (g[:, 1:] > g[:, :-1]).flatten()

root = sys.argv[1]
filas = []
for conjunto in ['entrenamiento', 'prueba']:
    for clase in sorted(os.listdir(os.path.join(root, conjunto))):
        carpeta = os.path.join(root, conjunto, clase)
        if not os.path.isdir(carpeta):
            continue
        for f in sorted(os.listdir(carpeta)):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                im = Image.open(os.path.join(carpeta, f))
                a = np.asarray(im)
                filas.append((conjunto, clase, f, im.size, hashlib.md5(a.tobytes()).hexdigest(), dhash(im)))

print('Total de imágenes:', len(filas))
conteo = collections.Counter((r[0], r[1]) for r in filas)
for (conj, cl), n in sorted(conteo.items()):
    print(f'  {conj:14s} {cl:20s} {n}')
print('Tamaños:', collections.Counter(r[3] for r in filas).most_common(3))

grupos = collections.defaultdict(list)
for r in filas:
    grupos[r[4]].append(r)
dup = [g for g in grupos.values() if len(g) > 1]
print('Grupos de duplicados exactos:', len(dup))
print('Duplicados exactos entre entrenamiento y prueba:', sum(1 for g in dup if len({x[0] for x in g}) > 1))

tr = np.array([r[5] for r in filas if r[0] == 'entrenamiento'])
te = np.array([r[5] for r in filas if r[0] == 'prueba'])
dmin = np.concatenate([(te[i:i+500, None, :] != tr[None]).sum(-1).min(1) for i in range(0, len(te), 500)])
print('Imágenes de prueba casi idénticas a una de entrenamiento (distancia dHash <= 3):', int((dmin <= 3).sum()))
print('Mediana de la distancia mínima prueba-entrenamiento:', float(np.median(dmin)))
