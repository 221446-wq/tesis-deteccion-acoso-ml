#!/usr/bin/env python3
"""Construye notebooks/04_probar_modelo.ipynb: cuaderno para probar el modelo m*
(BETO con ponderación) con relatos escritos por el usuario.

Usa las funciones de scripts/06_predecir.py, de modo que el cuaderno y el script
preparan el texto y clasifican exactamente igual.

Uso (desde la carpeta raíz):
    python scripts/construir_notebook_pred.py notebooks/04_probar_modelo.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/04_probar_modelo.ipynb
"""
import sys
from pathlib import Path

import nbformat as nbf

SALIDA = Path(sys.argv[1] if len(sys.argv) > 1 else "notebooks/04_probar_modelo.ipynb")


def md(t):
    return nbf.v4.new_markdown_cell(t.strip())


def code(t):
    return nbf.v4.new_code_cell(t.strip())


celdas = [
    md("""
# Probar el modelo con relatos nuevos

Este cuaderno carga el modelo elegido en la tesis, **m\\*** (BETO con ajuste fino y ponderación de clases), y clasifica relatos que usted escriba.

Cada relato recibe la misma preparación que el texto de entrenamiento: se anonimiza (correos, teléfonos, códigos y nombres tras un título, como «el profesor Quispe» → «el profesor [PERSONA]») y se quitan los emojis. El modelo devuelve la **probabilidad de que el relato describa acoso sexual**. Con 0,5 o más, el relato se clasifica como «con acoso», el mismo umbral que en la evaluación (Capítulo IV).

> **Importante.** El modelo se entrenó con un corpus **simulado**. Este cuaderno sirve para mostrar cómo funciona el procedimiento, no para decidir sobre casos reales. Con relatos que se alejan de las plantillas del corpus simulado puede equivocarse.

**Requisito:** haber descomprimido `Entrega_Datos_y_Modelo.zip` en la carpeta raíz (ver la sección 4 del README), para que exista `modelos/beto_ponderacion/`.
"""),
    md("## 1. Cargar el modelo"),
    code("""
import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
spec = importlib.util.spec_from_file_location("predecir", RAIZ / "scripts" / "06_predecir.py")
pred = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pred)

MODELO = RAIZ / "modelos" / "beto_ponderacion"      # m*; para comparar: RAIZ / "modelos" / "beto_sin_tratamiento"
assert (MODELO / "model.safetensors").exists(), "Falta el modelo: descomprima Entrega_Datos_y_Modelo.zip en la carpeta raíz"

DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"
lim = pred.cargar_limpieza()
tok = AutoTokenizer.from_pretrained(MODELO)
modelo = AutoModelForSequenceClassification.from_pretrained(MODELO).to(DISPOSITIVO).eval()
print(f"Modelo cargado: {MODELO.name} en {DISPOSITIVO}. Umbral: {pred.UMBRAL}")
"""),
    md("""
## 2. Función para clasificar

`clasificar(relatos)` recibe un relato o una lista de relatos y devuelve una tabla con el texto que recibe el modelo, la probabilidad de acoso y la clase.
"""),
    code("""
def probabilidades(textos_preparados):
    enc = tok(textos_preparados, truncation=True, max_length=pred.MAX_LENGTH, padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = modelo(**enc.to(DISPOSITIVO)).logits.float()
    return torch.softmax(logits, -1)[:, 1].cpu().numpy()


def clasificar(relatos):
    if isinstance(relatos, str):
        relatos = [relatos]
    preparados = [pred.preparar(lim, r) for r in relatos]
    prob = probabilidades(preparados)
    return pd.DataFrame({
        "relato": relatos,
        "texto que recibe el modelo": preparados,
        "probabilidad de acoso": prob.round(3),
        "clase": ["CON acoso sexual" if p >= pred.UMBRAL else "SIN acoso sexual" for p in prob],
    })


pd.set_option("display.max_colwidth", None)
"""),
    md("""
## 3. Ejemplos

Cuatro relatos escritos para esta prueba; no pertenecen al corpus. El último muestra un error del modelo: un relato sin acoso que queda apenas por encima del umbral.
"""),
    code("""
ejemplos = [
    "el profesor Quispe me dijo que si salía con él me subía la nota 😢",
    "en la biblioteca un chico se sentó a mi lado y me tocó la pierna aunque le dije que no",
    "un compañero me ayudó a estudiar para el examen de cálculo y aprobé",
    "el docente explicó el tema de manera muy clara y nos dio ejemplos",
]
clasificar(ejemplos)
"""),
    md("""
## 4. Pruebe con su propio relato

Escriba el relato entre las comillas y ejecute la celda (Shift + Enter).
"""),
    code("""
mi_relato = "un compañero de clase me manda mensajes con fotos que no le pedí y no deja de insistir"
clasificar(mi_relato)
"""),
    md("""
## 5. ¿Qué palabras influyeron más?

Para ver en qué se apoyó el modelo, se quita cada palabra del relato, una por vez, y se mide cuánto cambia su puntuación. Se usa la puntuación en escala logarítmica (*log-odds*: positiva = acoso, negativa = no acoso) y no la probabilidad, porque cuando la probabilidad está cerca de 1 casi no se mueve aunque la palabra importe. Un valor negativo grande indica que esa palabra empujaba la predicción hacia «con acoso»; uno positivo, que la empujaba hacia «sin acoso». Es una explicación aproximada (por oclusión), no una lectura del funcionamiento interno del modelo.
"""),
    code("""
def puntuaciones(textos_preparados):
    enc = tok(textos_preparados, truncation=True, max_length=pred.MAX_LENGTH, padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = modelo(**enc.to(DISPOSITIVO)).logits.float()
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()     # log-odds de «con acoso»


def palabras_influyentes(relato, n=8):
    texto = pred.preparar(lim, relato)
    palabras = texto.split()
    base = puntuaciones([texto])[0]
    sin_cada_una = [" ".join(palabras[:i] + palabras[i + 1:]) for i in range(len(palabras))]
    cambio = puntuaciones(sin_cada_una) - base
    tabla = pd.DataFrame({"palabra": palabras, "cambio al quitarla": cambio.round(2)})
    print(f"Probabilidad de acoso: {probabilidades([texto])[0]:.3f}  (puntuación log-odds: {base:.2f})")
    return tabla.reindex(tabla["cambio al quitarla"].abs().sort_values(ascending=False).index).head(n)


palabras_influyentes(mi_relato)
"""),
    md("""
## 6. Varios relatos a la vez

Puede clasificar una lista, o un archivo de texto con un relato por línea (por ejemplo `relatos.txt` en la carpeta raíz).
"""),
    code("""
lista = [
    "el ingeniero me pidió mi número para hablar de la tesis y después me escribía de noche diciéndome que era muy bonita",
    "fui a la oficina de orientación y me atendieron muy bien",
]
clasificar(lista)

# Desde un archivo (descomente las líneas):
# relatos = [l.strip() for l in (RAIZ / "relatos.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
# clasificar(relatos)
"""),
    md("""
## 7. Comprobación: el modelo cargado es el de la tesis

Se clasifican 300 relatos del conjunto de prueba y se comparan con las predicciones guardadas al evaluar m\\* (`resultados/03_experimentos/beto/predicciones_ponderacion.npz`). Deben coincidir en la clase, con diferencias de probabilidad del orden de 0,0001 (cálculo en GPU). Requiere el corpus descomprimido.
"""),
    code("""
import numpy as np

ids = pd.read_csv(RAIZ / "resultados/03_experimentos/beto/ids_prueba.csv").iloc[:300]
guardadas = np.load(RAIZ / "resultados/03_experimentos/beto/predicciones_ponderacion.npz")["prueba"][:300]
textos = ids.merge(pd.read_csv(RAIZ / "corpus/limpio/corpus_final.csv", usecols=["id_relato", "texto"]),
                   on="id_relato", how="left").texto.tolist()
nuevas = np.concatenate([probabilidades(textos[i:i + 50]) for i in range(0, len(textos), 50)])
coinciden = ((nuevas >= 0.5) == (guardadas >= 0.5)).mean()
print(f"Clase igual en {coinciden:.1%} de los relatos; diferencia máxima de probabilidad: {np.abs(nuevas - guardadas).max():.5f}")
assert coinciden == 1.0
"""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = celdas
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb["metadata"]["language_info"] = {"name": "python"}
SALIDA.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, SALIDA)
print(f"Escrito: {SALIDA}")
