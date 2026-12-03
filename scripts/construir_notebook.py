"""Construye notebooks/01_limpieza_y_EDA.ipynb (celdas de texto + código).
Las interpretaciones se leen de interpretaciones.json (clave -> markdown)."""
import json
import sys
from pathlib import Path

import nbformat as nbf

SALIDA = Path(sys.argv[1])
INTERP = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")) if len(sys.argv) > 2 else {}

celdas = []


def md(texto):
    celdas.append(nbf.v4.new_markdown_cell(texto.strip("\n")))


def code(texto):
    celdas.append(nbf.v4.new_code_cell(texto.strip("\n")))


def interp(clave):
    texto = INTERP.get(clave, "*(Interpretación pendiente: ejecutar el cuaderno y completar.)*")
    md("> **Interpretación.** " + texto.replace("\n", "\n> "))


# =============================================================================
md(r"""
# Limpieza y Análisis Exploratorio del Corpus de Relatos

**Tesis:** *Modelo BETO con ajuste fino para la clasificación binaria de acoso sexual en relatos de estudiantes de la UNSAAC*
**Autora:** Pamela Diaz Misme · **Asesor:** Mgt. Raúl Huillca Huallparimachi

Este cuaderno documenta, paso a paso, la **Fase 1 (perfilado y limpieza)** y la **Fase 2 (exploración y análisis de relaciones)** del corpus. Sigue la guía del curso *Seminario de Investigación II* para **datos de texto**. En cada paso se explica:

- **Qué se hizo**: la operación concreta sobre los datos.
- **Por qué**: la justificación metodológica.
- **Resultado**: tablas y figuras calculadas aquí mismo.
- **Interpretación**: qué significa el resultado y qué decisión justifica para el modelado.

> **Corpus simulado.** Los datos son un corpus **simulado** que reproduce la estructura del formulario de recolección (Anexo C) y los problemas esperados en los datos reales (duplicados, datos personales, faltas de ortografía, casos ambiguos y etiquetas contradictorias). Sirve para validar el procedimiento antes de la recolección real (400–600 relatos). Los resultados **no** miden la prevalencia del acoso en la UNSAAC ni el desempeño que tendrá el modelo con relatos reales.

| Parte | Contenido |
|---|---|
| 0 | Configuración del entorno |
| I. Limpieza | 1 Perfilado · 2 Criterios de inclusión · 3 Duplicados exactos · 3b Casi duplicados · 4 Nulos · 5 Textos inválidos · 6 Anonimización · 7 Normalización · 8 Atípicos · 9 Resumen |
| II. Exploración | 10 Clases · 11 Longitud por clase · 12 Mapa de calor mixto · 13 Frecuencia de términos · 14 Nubes de palabras · 15 Términos por clase · 16 Co-ocurrencia · 17 Similitud coseno · 18 Términos explícitos · 19 Síntesis |

**Cómo se ejecuta.** La limpieza la hacen dos *scripts*: `scripts/01_limpieza.py` (inclusión, duplicados exactos, nulos, anonimización y normalización; unos 4 minutos, repartidos entre los núcleos de la CPU) y `scripts/02_casi_duplicados.py` (relatos casi duplicados; unos 5 minutos). Este cuaderno **lee sus resultados** y los explica. Si se quiere repetir la limpieza desde aquí, basta con poner `EJECUTAR_LIMPIEZA = True` en la celda de configuración. El cuaderno es compatible con el entorno de referencia del profesor (Ubuntu 24.04, Python 3.12, 62 GB de RAM).
""")

md(r"""
## Relación con los antecedentes

Varias decisiones de este cuaderno aplican lo que enseñan los antecedentes del capítulo II:

| Decisión en este cuaderno | Antecedente que la motiva |
|---|---|
| La etiqueta «Información insuficiente» no se fuerza a una clase: esos relatos se guardan aparte como ambiguos (sección 5) | El criterio de información insuficiente viene de Gorissen et al. (2023), que codificaron como negativos los mensajes sin contexto suficiente |
| Los duplicados exactos y los casi duplicados se eliminan **antes** de dividir los datos (secciones 3 y 3b) | La fuga de información descrita por Kapoor y Narayanan (2023). Imbaquinga y Lara (2025) no describen cómo dividieron sus datos, de modo que no se puede descartar que mensajes de una misma conversación quedaran en entrenamiento y prueba |
| El desbalance se mide y se adopta el **macro F1** como métrica principal (sección 10) | Wijaya et al. (2022) trabajaron con un desbalance de 90 % frente a 10 %; Mohammadi et al. (2024) reportan métricas que parecen ponderadas por clase, que no son comparables con un macro F1 |
| Se buscan los términos que distinguen las clases (sección 15) y se mide cuántos relatos con acoso no tienen términos explícitos (sección 18) | Escobar et al. (2022) separaron testimonios con un clasificador basado en la frecuencia de las palabras; Kharitonova et al. (2025) observaron que los modelos dependen mucho de las palabras explícitas |
""")

md("## 0. Configuración del entorno")
code(r"""
import csv, json, os, re, subprocess, sys, unicodedata, warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from wordcloud import WordCloud

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.ParserWarning)
csv.field_size_limit(sys.maxsize)

# --- Rutas (el cuaderno vive en notebooks/) ---------------------------------
RAIZ = Path.cwd() if (Path.cwd() / "corpus").exists() else Path.cwd().parent
CRUDO = RAIZ / "corpus" / "formulario_etiquetado.csv"
LIMPIO = RAIZ / "corpus" / "limpio"
FINAL = LIMPIO / "corpus_final.csv"        # corpus definitivo para el modelado
RES1 = RAIZ / "resultados" / "01_limpieza"
FIG = RAIZ / "resultados" / "02_eda" / "figuras"
FIG.mkdir(parents=True, exist_ok=True)

EJECUTAR_LIMPIEZA = False      # True = vuelve a correr los scripts 01 y 02 (~20 min)
SEMILLA = 42                   # misma semilla en todo el cuaderno (reproducibilidad)
N_MUESTRA = 200_000            # relatos para los análisis de texto (por memoria)

# --- Estilo de las figuras ----------------------------------------------------
sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "pdf.fonttype": 42,  # texto real (seleccionable) en el PDF
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False})
COLOR = {0: "#4C72B0", 1: "#C44E52"}
NOMBRE_CLASE = {0: "Sin acoso (0)", 1: "Con acoso (1)"}

sys.path.insert(0, str(RAIZ / "scripts"))
from figuras_tesis import exportar_tesis

# Cálculos por bloques repartidos entre hilos (NumPy y SciPy liberan el GIL): mismos
# resultados que el bucle de uno en uno, en menos tiempo y sin copiar las matrices.
from concurrent.futures import ThreadPoolExecutor
HILOS = min(8, os.cpu_count() or 1)
def en_hilos(funcion, elementos):
    with ThreadPoolExecutor(HILOS) as ex:
        return list(ex.map(funcion, elementos))

def guardar(nombre, tesis=None, ancho=1.0, alto=None):
    # PNG a 300 ppp para el cuaderno; si la figura va en la tesis, además una versión
    # en PDF vectorial dibujada a su tamaño en la página (resultados/.../figuras/tesis/)
    plt.savefig(FIG / f"{nombre}.png")
    if tesis:
        exportar_tesis(plt.gcf(), FIG / "tesis" / f"{tesis}.pdf", ancho, alto)

def miles(n):
    return f"{n:,.0f}".replace(",", " ")

print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| raíz:", RAIZ)
""")

code(r"""
if EJECUTAR_LIMPIEZA:
    r = subprocess.run([sys.executable, str(RAIZ / "scripts" / "01_limpieza.py"),
                        "--entrada", str(CRUDO), "--salida-datos", str(LIMPIO),
                        "--salida-resultados", str(RES1)], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
    r = subprocess.run([sys.executable, str(RAIZ / "scripts" / "02_casi_duplicados.py"),
                        "--entrada", str(LIMPIO / "corpus_limpio.csv"), "--salida", str(FINAL),
                        "--resultados", str(RES1)], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])

resumen = json.loads((RES1 / "resumen_limpieza.json").read_text(encoding="utf-8"))
resumen_cd = json.loads((RES1 / "casi_duplicados_resumen.json").read_text(encoding="utf-8"))
print((RES1 / "log_limpieza.txt").read_text(encoding="utf-8"))
print((RES1 / "log_casi_duplicados.txt").read_text(encoding="utf-8"))
""")

code(r'''
def leer_crudo(ids):
    """Devuelve las filas originales (antes de limpiar) de los identificadores pedidos.
    El identificador R0000123 es la fila 123 del formulario; se lee el archivo en
    secuencia y se detiene al encontrar la última fila pedida."""
    objetivo = {int(i[1:]) for i in ids}
    tope, filas = max(objetivo), {}
    with CRUDO.open(encoding="utf-8", newline="") as f:
        lector = csv.reader(f)
        cab = next(lector)
        for n, fila in enumerate(lector, start=1):
            if n in objetivo:
                filas[f"R{n:07d}"] = dict(zip(cab, fila))
            if n >= tope:
                break
    return filas

COL_TEXTO = "Cuéntanos con tus propias palabras una situación de tu vida universitaria que quieras compartir."
''')

# =============================================================================
md(r"""
---
# PARTE I — PERFILADO Y LIMPIEZA

La guía del curso distingue la limpieza de datos tabulares de la de texto. En datos de texto **no se usan el IQR para eliminar registros ni el VIF**. Lo que corresponde es:

1. Filtrar registros no válidos.
2. Eliminar textos vacíos, duplicados y demasiado cortos.
3. Normalizar el texto: minúsculas, tildes, signos, emojis, palabras vacías y lematización.
4. **Documentar cuántos registros se eliminaron y por qué.**

Como el corpus contiene relatos sensibles, se añadieron dos pasos propios de este estudio: los **criterios de inclusión ética** y la **anonimización**.
""")

md("## 1. Perfilado inicial")
md(r"""
**Qué se hizo.** Antes de modificar nada se recorrió el formulario completo para conocer su tamaño, el tipo de cada variable, los valores nulos y los valores distintos de las variables categóricas.

**Por qué.** El perfilado es el punto de partida de toda limpieza: sin él no se puede saber si un nulo es un error, un dato opcional o una consecuencia del diseño del formulario, y cada tratamiento posterior depende de esa diferencia.
""")
code(r"""
perfil = pd.read_csv(RES1 / "perfilado_inicial.csv")
print(f"Formulario original: N = {miles(resumen['filas_originales'])} filas, p = {resumen['columnas']} columnas, "
      f"{resumen['filas_mal_formadas']} filas mal formadas")
print(f"Fechas de envío: {resumen['fechas'][0]} a {resumen['fechas'][1]}")
perfil
""")
code(r"""
valores = pd.read_csv(RES1 / "valores_categoricos.csv")
for var in ["consentimiento", "mayor_edad", "matriculado", "area", "semestre", "etiqueta_texto"]:
    v = valores[valores.variable == var].set_index("valor")["frecuencia"]
    print(f"\n{var}:"); print((v.to_frame("n").assign(pct=lambda d: (100 * d.n / d.n.sum()).round(1))).to_string())
""")
code(r"""
# ¿Los nulos son errores o consecuencia del formulario? Se cruzan los campos de inclusión
# con la presencia de relato (sin cargar los textos en memoria).
patron = pd.read_csv(
    CRUDO, dtype=str, keep_default_na=False,
    usecols=["¿Has leído la información del estudio y aceptas participar voluntariamente?",
             "¿Tienes 18 años o más?", "¿Estás matriculado/a en la UNSAAC en el semestre actual?", COL_TEXTO],
    converters={COL_TEXTO: lambda s: "con relato" if s.strip() else "VACÍO"})
patron.columns = ["consentimiento", "mayor_edad", "matriculado", "relato"]
patron = patron.replace("", "VACÍO").value_counts().rename("registros").reset_index()
patron
""")
code(r"""
fig, ax = plt.subplots(figsize=(8, 3.8))
p = perfil.set_index("variable")["pct_nulos"].sort_values()
tipo = {"mayor_edad": "Estructural", "matriculado": "Estructural", "texto": "Estructural",
        "etiqueta_texto": "Estructural", "etiqueta": "Estructural + sin etiqueta",
        "area": "Opcional", "semestre": "Opcional", "clave_retiro": "Opcional"}
colores = [{"Estructural": "#8C8C8C", "Opcional": "#DD8452", "Estructural + sin etiqueta": "#C44E52"}.get(tipo.get(v), "#4C72B0") for v in p.index]
ax.barh(p.index, p.values, color=colores)
for i, v in enumerate(p.values):
    ax.text(v + 0.5, i, f"{v:.1f} %", va="center", fontsize=9)
ax.set_xlabel("% de valores nulos"); ax.set_title("Valores nulos por variable en el formulario original")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#8C8C8C", label="Nulo estructural (el formulario se cierra)"),
                   Patch(color="#C44E52", label="Estructural + relatos sin etiqueta"),
                   Patch(color="#DD8452", label="Pregunta opcional")], loc="lower right", fontsize=8)
guardar("01_nulos_por_variable"); plt.show()
""")
interp("perfilado")

# -----------------------------------------------------------------------------
md("## 2. Criterios de inclusión (ética)")
md(r"""
**Qué se hizo.** Se excluyeron los registros de quienes no aceptaron participar, no son mayores de edad o no están matriculados en la UNSAAC.

**Por qué.** Un relato sin consentimiento, de un menor de edad o de alguien fuera de la población de estudio **no puede usarse**, aunque su texto sea válido. En la guía del curso estos casos equivalen a los *valores imposibles por dominio* de los datos tabulares (por ejemplo, asistencia > 100 %): no son errores que se puedan corregir, sino registros que no pertenecen al estudio. Por eso se aplican antes que cualquier otro filtro.
""")
code(r"""
desc = pd.read_csv(RES1 / "descartes_por_motivo.csv")
desc["pct_del_total"] = desc["pct_del_total"].round(2)
desc
""")
interp("inclusion")

# -----------------------------------------------------------------------------
md("## 3. Eliminación de duplicados exactos")
md(r"""
**Qué se hizo.** Se aplicaron dos criterios, en este orden:

1. **Duplicado exacto de fila**: todas las columnas iguales, incluida la marca temporal. Es un mismo envío registrado dos veces.
2. **Duplicado de relato**: el mismo texto enviado más de una vez. Se compara el texto **ya anonimizado y normalizado** (minúsculas, sin tildes ni signos), de modo que dos copias que solo difieren en un número de teléfono o en la puntuación se reconocen como la misma. Se conserva la **primera aparición** en orden de llegada.

Además, si dos copias del mismo relato tenían **etiquetas distintas**, se eliminó también la copia conservada, porque no se puede saber cuál es la correcta.

**Por qué.** Un duplicado es el mismo relato contado dos veces, así que imputarlo o fusionarlo no tiene sentido. Mantenerlo es peligroso: si una copia queda en el entrenamiento y la otra en la prueba, el modelo «reconoce» el relato en vez de clasificarlo, y las métricas salen infladas. Es la **fuga de información** que señala Kapoor y Narayanan (2023).
""")
code(r"""
d = resumen["descartes"]
print(f"Duplicados exactos de fila:            {miles(d.get('duplicado_fila', 0))}")
print(f"Duplicados de relato:                  {miles(d.get('duplicado_texto', 0))}")
print(f"Grupos con etiquetas contradictorias:  {miles(d.get('etiqueta_contradictoria', 0))} "
      f"({resumen['etiquetas_contradictorias_en_duplicados']} copias en conflicto)")

# Relatos que más se repetían en el formulario (texto original, antes de deduplicar)
descartes = pd.read_csv(LIMPIO / "descartes.csv")
ej_dup = descartes.loc[descartes.motivo == "duplicado_texto", "id_relato"].head(3).tolist()
for i, f in leer_crudo(ej_dup).items():
    print(f"\n[{i}] duplicado eliminado → «{f[COL_TEXTO][:220]}…»")
""")
interp("duplicados")

# -----------------------------------------------------------------------------
md("## 3b. Eliminación de relatos casi duplicados")
md(r"""
**Qué se hizo.** El paso anterior solo elimina copias **exactas**. Quedan, sin embargo, **variantes casi idénticas** del mismo relato: otra fórmula de saludo («Hola,» o «Bueno no sé cómo empezar»), el mismo texto en MAYÚSCULAS, «q» en lugar de «que» o un actor cambiado. Para detectarlas se siguieron estos pasos:

1. **Representación.** Cada relato se representó con TF-IDF de unigramas y bigramas de `texto_procesado`.
2. **Umbral.** Se consideraron casi duplicados los pares con **similitud coseno ≥ 0,85**, el umbral que fija la tesis.
3. **Búsqueda.** Comparar todos los pares de 861 000 relatos implicaría unos 370 mil millones de comparaciones. Por eso se usó **MinHash-LSH**: un MinHash de 63 permutaciones sobre las palabras de cada relato, dividido en 21 bandas, propone los pares *candidatos* (los que comparten al menos una banda). Luego se calcula el coseno exacto solo para esos candidatos.
4. **Pasadas.** Como LSH es probabilístico, el proceso se repitió en **varias pasadas**, con permutaciones nuevas, hasta que casi no aparecieron pares nuevos.
5. **Decisión.** El corpus se recorre en orden de llegada. Si un relato es casi igual a otro anterior que se conserva, se elimina y se registra **de cuál es copia** y con qué similitud. Si las dos copias tienen **etiquetas distintas**, se eliminan ambas, igual que con los duplicados exactos.
6. **Validación.** En una muestra aleatoria de 20 000 relatos se buscó, por fuerza bruta, el relato más parecido de cada uno, **antes y después** del paso.

**Por qué.** Es la misma razón que con los duplicados exactos, pero aquí el riesgo es mayor porque estas variantes **no se ven** a simple vista. Si una variante queda en el entrenamiento y otra en la prueba, el modelo reconoce la historia en vez de clasificarla, y las métricas se inflan. Hacerlo en la limpieza, y no solo al dividir los datos, deja **un único ejemplar de cada historia** para todos los análisis siguientes.
""")
code(r"""
cd = resumen_cd
print(f"Relatos de entrada: {miles(cd['relatos_entrada'])} | pasadas: {len(cd['pasadas'])} | "
      f"pares candidatos: {miles(cd['pares_candidatos'])} | verificados (coseno ≥ {cd['umbral_coseno']}): {miles(cd['pares_verificados'])}")
print(f"Eliminados como casi duplicado: {miles(cd['eliminados_casi_duplicado'])} | "
      f"por etiqueta contradictoria: {miles(cd['eliminados_contradictorios'])} | conservados: {miles(cd['conservados'])} "
      f"({cd['pct_conservado']} % del corpus de entrada)")
print(f"Relatos conservados que tenían variantes: {miles(cd['relatos_con_variantes'])} | "
      f"máximo de variantes de un mismo relato: {cd['max_variantes_de_un_relato']}")

pas = pd.DataFrame(cd["pasadas"])
val = pd.read_csv(RES1 / "figuras_datos" / "validacion_vecino.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 3.8))
a1.bar(pas.pasada, pas.eliminados, color="#4C72B0")
a1.set_xlabel("Pasada de MinHash-LSH"); a1.set_ylabel("Relatos eliminados"); a1.set_title("Eliminados en cada pasada")
for m, c in (("antes", "#C44E52"), ("despues", "#4C72B0")):
    a2.hist(val.loc[val.momento == m, "similitud_vecino"], bins=50, alpha=0.6, color=c,
            label=f"{'Antes' if m == 'antes' else 'Después'}: {100 * (val.loc[val.momento == m, 'similitud_vecino'] >= 0.85).mean():.1f} % ≥ 0,85")
a2.axvline(0.85, color="black", ls="--"); a2.legend()
a2.set_xlabel("Similitud con el relato más parecido (muestra de 20 000)"); a2.set_ylabel("Relatos")
a2.set_title("Validación por fuerza bruta")
guardar("04_casi_duplicados"); plt.show()
""")
code(r"""
# Ejemplos: cada relato eliminado junto al relato del que es copia
dcd = pd.read_csv(LIMPIO / "descartes_casi_duplicados.csv")
display(dcd.motivo.value_counts().rename("relatos").to_frame())
ej = pd.concat([dcd[(dcd.motivo == "casi_duplicado") & dcd.similitud.between(0.85, 0.86)].head(2),
                dcd[(dcd.motivo == "casi_duplicado") & (dcd.similitud > 0.97)].head(1),
                dcd[(dcd.motivo == "casi_duplicado_contradictorio") & dcd.copia_de.notna()].head(2)])
buscar = set(ej.id_relato) | set(ej.copia_de)
textos = {}
for trozo in pd.read_csv(LIMPIO / "corpus_limpio.csv", usecols=["id_relato", "texto", "etiqueta"], chunksize=100_000):
    textos.update({r.id_relato: (r.texto, r.etiqueta) for r in trozo[trozo.id_relato.isin(buscar)].itertuples()})
    if buscar <= textos.keys():
        break
for r in ej.itertuples():
    (ta, ea), (tb, eb) = textos[r.copia_de], textos[r.id_relato]
    print(f"{r.motivo} · coseno = {r.similitud:.3f}\n  CONSERVADO [{r.copia_de}] (etiqueta {ea}): {ta[:230]}\n"
          f"  ELIMINADO  [{r.id_relato}] (etiqueta {eb}): {tb[:230]}\n")
""")
interp("casi_duplicados")

# -----------------------------------------------------------------------------
md("## 4. Tratamiento de valores nulos")
md(r"""
**Qué se hizo y por qué**, variable por variable:

| Variable | Tratamiento | Justificación |
|---|---|---|
| `etiqueta` (objetivo) | Eliminar el registro | Imputar la variable a predecir crea casos falsos y sesga el modelo (mismo criterio que la guía aplica a la *Nota Final*). |
| `texto` | Eliminar el registro | Un relato vacío no se puede reconstruir; además, todos eran nulos estructurales. |
| `area`, `semestre` | Categoría explícita «No respondió» | Son preguntas **opcionales**. Rellenarlas con la moda inventaría un dato sobre la persona. Es el equivalente categórico de imputar con la mediana: no distorsiona la distribución y deja el hueco a la vista. No entran al modelo, que solo usa el texto. |
| `clave_retiro` | Se separa a un archivo restringido | No aporta al modelo y permite vincular un relato con su autor. Solo se usa si alguien pide retirar su relato. |
""")
code(r"""
pd.DataFrame({
    "variable": ["area", "semestre"],
    "'No respondió' en el corpus final": [(pd.read_csv(FINAL, usecols=[c])[c] == "No respondió").sum() for c in ("area", "semestre")],
}).assign(pct=lambda t: (100 * t.iloc[:, 1] / resumen_cd["conservados"]).round(1))
""")
interp("nulos")

# -----------------------------------------------------------------------------
md("## 5. Textos inválidos")
md(r"""
**Qué se hizo.** Se buscaron cuatro tipos de texto inválido:

- **Textos de prueba o relleno**, escritos solo para llenar el mínimo de caracteres («hola hola prueba 123»).
- **Relatos con información insuficiente**, que los anotadores no pudieron clasificar.
- **Caracteres corruptos**, por errores de codificación.
- **Textos demasiado cortos**, de menos de 5 palabras.

**Por qué.** Los textos de prueba no son relatos y solo añaden ruido. Los relatos con información insuficiente no tienen etiqueta binaria, así que no pueden usarse para entrenar, pero **no se borran**: se guardan aparte (`ambiguos.csv`) porque son justamente los casos difíciles, útiles para analizar los errores del modelo. La guía pide eliminar los textos muy cortos (menos de 3 a 5 palabras) porque no tienen contexto.
""")
code(r"""
for motivo in ["texto_prueba", "ambiguo"]:
    ids = descartes.loc[descartes.motivo == motivo, "id_relato"].head(2).tolist()
    print(f"=== {motivo}: {miles(d.get(motivo, 0))} registros")
    for i, f in leer_crudo(ids).items():
        print(f"  [{i}] «{f[COL_TEXTO][:230]}»")
print(f"\nCorruptos: {d.get('corrupto', 0)} · Menos de 5 palabras: {d.get('muy_corto', 0)} · "
      f"relato más corto del corpus limpio: {resumen['longitud_palabras']['min']} palabras")
""")
interp("invalidos")

# -----------------------------------------------------------------------------
md("## 6. Anonimización")
md(r"""
**Qué se hizo.** Los datos que permiten reconocer a una persona se reemplazaron por marcadores.

- **Números y contactos**: celulares (9 dígitos que empiezan por 9) → `[TELEFONO]`; códigos de estudiante (6 dígitos) → `[CODIGO]`; DNI, correos, enlaces y usuarios → `[DNI]`, `[CORREO]`, `[URL]`, `[USUARIO]`; cualquier otro token con 5 o más dígitos → `[NUMERO]`.
- **Nombres y apellidos**, en dos pasadas:
  1. Se recogen las palabras con mayúscula que siguen a un título o trato («profesor **Vargas**», «mi amiga **Rosa**») y que aparecen al menos 3 veces.
  2. Se reemplazan esas palabras en todo el corpus, con o sin mayúscula.

  Los nombres que también son palabras comunes («Flores», «Rosa», «Quise») solo se reemplazan después de un título, y ese título se reconoce aunque esté mal escrito («profsor», «docentte»).

**Por qué.** Es un requisito ético del estudio, y además evita que el modelo aprenda nombres propios en lugar de conductas. Se hace **antes** de deduplicar, para que dos copias que solo difieren en el teléfono cuenten como duplicado.
""")
code(r"""
anon = pd.read_csv(RES1 / "anonimizacion.csv")
display(anon)
print("Nombres detectados:", ", ".join(resumen["nombres_detectados"]))
print("Solo tras título (también son palabras comunes):", ", ".join(resumen["nombres_solo_con_contexto"]))
""")
code(r"""
# Antes y después: se buscan en el corpus limpio relatos con cada marcador
ejemplos = {}
with (LIMPIO / "corpus_limpio.csv").open(encoding="utf-8", newline="") as f:
    for fila in csv.DictReader(f):
        for m in ["[PERSONA]", "[TELEFONO]", "[CODIGO]"]:
            if m in fila["texto"] and m not in ejemplos:
                ejemplos[m] = (fila["id_relato"], fila["texto"])
        if len(ejemplos) == 3:
            break
crudos = leer_crudo([v[0] for v in ejemplos.values()])
for m, (i, limpio) in ejemplos.items():
    print(f"{m}  [{i}]\n  ANTES:   {crudos[i][COL_TEXTO][:200]}\n  DESPUÉS: {limpio[:200]}\n")
""")
interp("anonimizacion")

# -----------------------------------------------------------------------------
md("## 7. Normalización del texto: dos versiones de cada relato")
md(r"""
**Qué se hizo.** De cada relato se generaron dos versiones:

| Columna | Para qué modelo | Transformaciones |
|---|---|---|
| `texto` | **BETO** | Anonimizado, sin emojis, espacios normalizados. **Se conservan** mayúsculas, tildes, signos y palabras vacías. |
| `texto_procesado` | **TF-IDF** (regresión logística, SVM, Naïve Bayes) y esta exploración | Pasos de la guía, en orden: (1) minúsculas; (2) quitar marcadores, risas y signos; (3) expandir abreviaturas de chat («q» → «que», «xq» → «porque», «profe» → «profesor»); (4) quitar palabras vacías (lista de Snowball); (5) lematizar con *simplemma*; (6) quitar tildes, conservando la ñ. |

**Por qué hay dos versiones.** La guía propone minúsculas, palabras vacías y lematización para representar el texto con TF-IDF, donde cada palabra es una columna. **BETO funciona de otra forma**: representa cada palabra según la oración completa, así que borrar «me», «no» o «sin», o reducir «tocó» a «tocar», le quitaría justo la información que usa.

**Decisión sobre las negaciones.** De la lista de palabras vacías se excluyeron *no, ni, nada, nadie, nunca, sin, tampoco, jamás* y *contra*. En este problema la negación cambia el sentido: «me mandaba fotos íntimas **sin** que ella pidiera».

**Orden de los pasos.** Se lematiza **antes** de quitar las tildes porque el lematizador las necesita: «dormía» → «dormir», pero «dormia» no se reconoce.
""")
code(r"""
muestra_norm = pd.read_csv(LIMPIO / "corpus_limpio.csv", nrows=4, usecols=["id_relato", "texto", "texto_procesado"])
crudos = leer_crudo(muestra_norm.id_relato.tolist())
for _, r in muestra_norm.iterrows():
    print(f"[{r.id_relato}]\n  ORIGINAL:        {crudos[r.id_relato][COL_TEXTO]}\n"
          f"  texto (BETO):    {r.texto}\n  texto_procesado: {r.texto_procesado}\n")
print("Lematización aplicada:", resumen["lematizacion"], "| emojis eliminados en", miles(resumen["emojis"]["relatos"]), "relatos")
""")
interp("normalizacion")

# =============================================================================
md("## Carga del corpus limpio")
md(r"""
Desde aquí se trabaja con el **corpus final** (`corpus_final.csv`), es decir, después de eliminar los casi duplicados. Se cargan **todas** sus columnas numéricas y categóricas. De los textos solo se guarda qué marcadores contiene cada relato, porque los textos completos ocupan demasiada memoria en un equipo de 8 GB.

Para los análisis de vocabulario (secciones 13 a 18) se toma una **muestra aleatoria de 200 000 relatos** (≈ 35 %) con semilla fija. Con ese tamaño, las proporciones se estiman con un error menor de ±0,3 puntos porcentuales, así que las conclusiones no cambian respecto del corpus completo.
""")
code(r"""
def marcadores(s):
    return ("P" if "[PERSONA]" in s else "") + ("T" if "[TELEFONO]" in s else "") + ("C" if "[CODIGO]" in s else "")

df = pd.read_csv(FINAL,
                 usecols=["id_relato", "fecha", "area", "semestre", "texto", "n_palabras", "n_tokens_procesados", "etiqueta"],
                 converters={"texto": marcadores}, dtype={"area": "category", "semestre": "category"})
df = df.rename(columns={"texto": "marcadores"})
df["tiene_persona"] = df.marcadores.str.contains("P").astype(int)
df["tiene_telefono"] = df.marcadores.str.contains("T").astype(int)
df["tiene_codigo"] = df.marcadores.str.contains("C").astype(int)
df["dia_envio"] = pd.to_datetime(df.fecha, format="%d/%m/%Y %H:%M:%S").dt.day
df = df.drop(columns=["marcadores", "fecha"])

rng = np.random.default_rng(SEMILLA)
p = N_MUESTRA / len(df)
txt = pd.read_csv(FINAL, usecols=["id_relato", "texto", "texto_procesado", "etiqueta"],
                  skiprows=lambda i: i > 0 and rng.random() > p)
print(f"Corpus final: {miles(len(df))} relatos | muestra para texto: {miles(len(txt))} relatos")
df.head()
""")

# -----------------------------------------------------------------------------
md("## 8. Valores atípicos de longitud (IQR, solo detección)")
md(r"""
**Qué se hizo.** Se aplicó el rango intercuartílico al número de palabras de cada relato:

$$IQR = Q_3 - Q_1, \qquad \text{límites} = [\,Q_1 - 1{,}5\cdot IQR,\; Q_3 + 1{,}5\cdot IQR\,]$$

**Por qué solo detección.** La guía es explícita: el IQR **detecta**, y cada atípico se revisa antes de decidir. Un relato largo no es un error de registro, como no lo eran las «más de 12 horas de estudio» del caso de ejemplo. Por eso se revisa en qué clase caen los atípicos y si caben en la entrada de BETO.
""")
code(r"""
v = df.n_palabras
q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
q = {"q1": q1, "mediana": med, "q3": q3, "iqr": q3 - q1, "lim_inf": q1 - 1.5 * (q3 - q1), "lim_sup": q3 + 1.5 * (q3 - q1)}
display(pd.DataFrame({"palabras": v.describe(percentiles=[.25, .5, .75, .99]).round(1),
                      "tokens procesados": df.n_tokens_procesados.describe(percentiles=[.25, .5, .75, .99]).round(1)}).T
        .assign(IQR=[q["iqr"], np.nan], lim_inf=[q["lim_inf"], np.nan], lim_sup=[q["lim_sup"], np.nan]))
atip = df.n_palabras > q["lim_sup"]
print(f"Atípicos altos: {miles(atip.sum())} ({100 * atip.mean():.1f} %) | % con acoso entre atípicos: "
      f"{100 * df.loc[atip, 'etiqueta'].mean():.1f} % vs {100 * df.loc[~atip, 'etiqueta'].mean():.1f} % en el resto")

fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
a1.hist(df.n_palabras, bins=range(25, 165), color="#4C72B0")
a1.axvspan(q["lim_sup"], 165, color="#C44E52", alpha=0.08)
a1.axvline(q["lim_sup"], color="#C44E52", ls="--", label=f"Límite superior IQR = {q['lim_sup']}")
a1.axvline(q["mediana"], color="black", lw=1, label=f"Mediana = {q['mediana']:.0f}")
a1.set_ylabel("Relatos"); a1.legend(); a1.set_title("Longitud de los relatos (corpus final)")
a2.boxplot(df.n_palabras, orientation="horizontal", widths=0.6, showfliers=False, patch_artist=True,
           boxprops=dict(facecolor="#4C72B0", alpha=0.3))
a2.set_yticks([]); a2.set_xlabel("Número de palabras")
guardar("02_longitud_iqr"); plt.show()

ej = df.loc[atip].id_relato.iloc[0]   # el primero en orden de llegada (lectura rápida)
print(f"Ejemplo de relato atípico [{ej}]:\n", leer_crudo([ej])[ej][COL_TEXTO])
""")
interp("atipicos")

# -----------------------------------------------------------------------------
md("## 9. Resumen de la limpieza: embudo de purificación")
code(r"""
emb = pd.read_csv(RES1 / "embudo_final.csv")
display(emb)
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.barh(emb.etapa, emb.restantes / 1000, color="#4C72B0")
ax.invert_yaxis()
for i, r in emb.iterrows():
    etiqueta = miles(r.restantes) if i == 0 else f"−{miles(r.eliminados)}"
    ax.text(r.restantes / 1000 + 8, i, etiqueta, va="center", fontsize=9)
ax.set_xlim(0, 1250); ax.set_xlabel("Registros restantes (miles)")
ax.set_title(f"Embudo de limpieza: {miles(emb.restantes.iloc[0])} → {miles(emb.restantes.iloc[-1])} relatos")
guardar("03_embudo", "fig4_embudo", 0.9); plt.show()
""")
interp("embudo")

# =============================================================================
md(r"""
---
# PARTE II — EXPLORACIÓN Y ANÁLISIS DE RELACIONES

La guía indica qué figura corresponde a cada tipo de dato. Este corpus tiene **texto** (el relato) y unas pocas variables **tabulares** (etiqueta, área, semestre, longitud y presencia de marcadores). Por eso se combinan:

- **Texto**: frecuencia de términos, nube de palabras, longitud, **mapa de calor de co-ocurrencia** y **mapa de calor de similitud coseno**.
- **Tabulares mixtas**: un **mapa de calor mixto** con Spearman para las variables numéricas, Cramér's V para las categóricas y la razón de correlación η para los pares categórica–numérica.

La pregunta que guía toda la exploración es: **¿dónde está la señal que distingue un relato con acoso de uno sin acoso, y hay atajos que el modelo podría aprender por error?**
""")

md("## 10. Distribución de clases")
md(r"""
**Qué se hizo.** Se contó cuántos relatos hay de cada clase.

**Por qué.** La guía advierte que un desbalance fuerte (del tipo 1000 contra 50) es un problema grave. Con clases desbalanceadas, un modelo puede alcanzar alta exactitud prediciendo siempre la clase mayoritaria. Por eso la tesis usa el **macro F1** y compara tratamientos del desbalance.
""")
code(r"""
cl = df.etiqueta.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar([NOMBRE_CLASE[i] for i in cl.index], cl.values, color=[COLOR[i] for i in cl.index])
for i, v in enumerate(cl.values):
    ax.text(i, v, f"{miles(v)}\n({100 * v / cl.sum():.1f} %)", ha="center", va="bottom")
ax.set_ylim(0, cl.max() * 1.2); ax.set_ylabel("Relatos"); ax.set_title("Distribución de clases")
guardar("10_clases"); plt.show()
print(f"Razón de desbalance: {cl[0] / cl[1]:.2f} relatos sin acoso por cada relato con acoso")
print(f"Exactitud de un clasificador que siempre dice 'sin acoso': {100 * cl[0] / cl.sum():.1f} % (pero macro F1 = {0.5 * 2 * (cl[0]/cl.sum()) / (1 + cl[0]/cl.sum()):.3f})")
""")
interp("clases")

# -----------------------------------------------------------------------------
md("## 11. Longitud del relato según la clase")
md(r"""
**Qué se hizo.** Se comparó la distribución del número de palabras entre las dos clases con un histograma, un diagrama de caja y la **prueba U de Mann-Whitney**, que es la versión de Kruskal-Wallis para dos grupos y la que la guía recomienda para pares categórica–numérica cuando los datos no son normales. Se calculó además el tamaño del efecto, con la **correlación biserial por rangos**.

**Por qué.** Si una clase fuera sistemáticamente más larga, el modelo podría clasificar por longitud en vez de por contenido. Con más de medio millón de relatos cualquier diferencia mínima sale «significativa», así que lo que se interpreta es el **tamaño del efecto**: alrededor de 0,1 es pequeño, de 0,3 mediano y de 0,5 o más grande.
""")
code(r"""
# Normalidad: con n > 50 la guía indica Kolmogorov-Smirnov (sobre los datos estandarizados)
z = (df.n_palabras - df.n_palabras.mean()) / df.n_palabras.std()
ks = stats.kstest(z.sample(50_000, random_state=SEMILLA), "norm")
print(f"Kolmogorov-Smirnov (normalidad de la longitud): D = {ks.statistic:.3f}, p = {ks.pvalue:.2e} → "
      f"{'no normal' if ks.pvalue < 0.05 else 'normal'}; se usan pruebas no paramétricas")

g0, g1 = df.loc[df.etiqueta == 0, "n_palabras"], df.loc[df.etiqueta == 1, "n_palabras"]
u = stats.mannwhitneyu(g1, g0, alternative="two-sided")
rbc = 2 * u.statistic / (len(g0) * len(g1)) - 1
display(df.groupby("etiqueta")[["n_palabras", "n_tokens_procesados"]].describe().T.round(1))
print(f"Mann-Whitney U: p = {u.pvalue:.2e} | correlación biserial por rangos = {rbc:.3f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2, 1]})
for c in (0, 1):
    a1.hist(df.loc[df.etiqueta == c, "n_palabras"], bins=range(25, 165), density=True, alpha=0.55,
            color=COLOR[c], label=NOMBRE_CLASE[c])
a1.set_xlabel("Número de palabras"); a1.set_ylabel("Densidad"); a1.legend(frameon=False, loc="upper right"); a1.set_title("Histograma por clase")
sns.boxplot(data=df, x="etiqueta", y="n_palabras", hue="etiqueta", palette=COLOR, legend=False, ax=a2, showfliers=False)
a2.set_xticks([0, 1], ["Sin acoso\n(0)", "Con acoso\n(1)"]); a2.set_xlabel(""); a2.set_ylabel("Número de palabras"); a2.set_title("Diagrama de caja")
guardar("11_longitud_por_clase", "fig4_longitud_clase", 1.0); plt.show()
""")
md(r"""
**¿Cuánto vale la longitud como atajo?** Se prueba un clasificador trivial que no lee el relato: «si tiene más de *k* palabras → acoso», con todos los umbrales *k* posibles. Si un clasificador así lograra un macro F1 alto, BETO podría aprenderlo en lugar de entender el contenido, y habría que controlarlo en la evaluación.
""")
code(r"""
from sklearn.metrics import f1_score
res_k = pd.DataFrame([{"umbral": k, "macro_F1": f1_score(df.etiqueta, (df.n_palabras > k).astype(int), average="macro")}
                      for k in range(35, 90)])
mejor_k = res_k.loc[res_k.macro_F1.idxmax()]
print(f"Mejor regla de longitud: 'más de {mejor_k.umbral:.0f} palabras → acoso'  →  macro F1 = {mejor_k.macro_F1:.3f}")
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(res_k.umbral, res_k.macro_F1, color="#C44E52"); ax.axvline(mejor_k.umbral, ls="--", color="gray")
ax.set_xlabel("Umbral k (palabras)"); ax.set_ylabel("Macro F1"); ax.set_title("Clasificar solo por longitud: 'más de k palabras → acoso'")
guardar("11b_atajo_longitud"); plt.show()
""")
interp("longitud")

# -----------------------------------------------------------------------------
md("## 12. Mapa de calor mixto: variables del formulario y posibles atajos")
md(r"""
**Qué se hizo.** Se construyó **un solo mapa de calor** con todas las variables tabulares, usando en cada par la medida que corresponde a su tipo, como recomienda la guía:

| Par de variables | Medida | Rango |
|---|---|---|
| numérica – numérica | Spearman (\|ρ\|), porque la longitud no es normal | 0 – 1 |
| categórica – categórica | Cramér's V con corrección de sesgo | 0 – 1 |
| categórica – numérica | Razón de correlación η | 0 – 1 |

Variables: la **etiqueta**; el **área** y el **semestre**; la **longitud** en palabras y en *tokens* procesados; el **día de envío**; y si el relato contiene los marcadores **[PERSONA]**, **[TELEFONO]** o **[CODIGO]**.

**Por qué.** Este mapa cumple tres funciones de la guía:

1. Muestra si alguna variable del formulario **predice la etiqueta**, es decir, la fila de la etiqueta.
2. Detecta **redundancia** entre variables, con valores mayores de 0,85.
3. Funciona como **control de fuga**. Si los marcadores de anonimización o la fecha estuvieran asociados a la etiqueta, BETO podría aprender ese atajo (por ejemplo, «si hay [PERSONA], es acoso») en vez de entender el relato.
""")
code(r"""
def cramers_v(x, y):
    t = pd.crosstab(x, y).values
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    n = t.sum(); r, k = t.shape
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_, k_ = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return np.sqrt(phi2 / max(1e-12, min(k_ - 1, r_ - 1)))

def eta(cat, num):
    g = num.groupby(cat, observed=True)
    media = num.mean()
    return np.sqrt((g.count() * (g.mean() - media) ** 2).sum() / ((num - media) ** 2).sum())

CATEG = ["etiqueta", "area", "semestre", "tiene_persona", "tiene_telefono", "tiene_codigo"]
NUM = ["n_palabras", "n_tokens_procesados", "dia_envio"]
vars_ = CATEG + NUM
M = pd.DataFrame(np.eye(len(vars_)), index=vars_, columns=vars_)
for i, a in enumerate(vars_):
    for b in vars_[i + 1:]:
        if a in CATEG and b in CATEG:   v = cramers_v(df[a], df[b])
        elif a in NUM and b in NUM:     v = abs(stats.spearmanr(df[a], df[b]).statistic)
        else:
            c, n = (a, b) if a in CATEG else (b, a)
            v = eta(df[c], df[n])
        M.loc[a, b] = M.loc[b, a] = v

nombres = {"etiqueta": "Etiqueta (Y)", "area": "Área", "semestre": "Semestre", "tiene_persona": "Tiene [PERSONA]",
           "tiene_telefono": "Tiene [TELEFONO]", "tiene_codigo": "Tiene [CODIGO]", "n_palabras": "N.º palabras",
           "n_tokens_procesados": "N.º tokens proc.", "dia_envio": "Día de envío"}
fig, ax = plt.subplots(figsize=(8.5, 7))
sns.heatmap(M.rename(index=nombres, columns=nombres), annot=True, fmt=".2f", cmap="Reds", vmin=0, vmax=1,
            square=True, cbar_kws={"label": "Fuerza de asociación (0 a 1)", "shrink": 0.8}, ax=ax, annot_kws={"size": 9})
ax.set_title("Mapa de calor mixto (Spearman · Cramér's V · η)")
guardar("12_mapa_calor_mixto", "fig4_mapa_mixto", 0.85); plt.show()
M.loc["etiqueta"].drop("etiqueta").sort_values(ascending=False).round(3).to_frame("asociación con la etiqueta")
""")
code(r"""
# Mapa de medias (guía, sección 2.3): % de relatos con acoso por área y semestre
tabla = pd.crosstab(df.area, df.semestre, values=df.etiqueta, aggfunc="mean") * 100
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.heatmap(tabla, annot=True, fmt=".1f", cmap="Reds", cbar_kws={"label": "% con acoso"}, ax=ax)
ax.set_title("% de relatos con acoso por área y semestre"); ax.set_xlabel("Semestre"); ax.set_ylabel("Área")
guardar("12b_mapa_medias_area_semestre"); plt.show()
chi = stats.chi2_contingency(pd.crosstab(df.area, df.etiqueta))
print(f"Chi-cuadrado área × etiqueta: χ² = {chi[0]:.1f}, p = {chi[1]:.2e}, V = {cramers_v(df.area, df.etiqueta):.3f}")
""")
interp("mixto")

# -----------------------------------------------------------------------------
md("## 13. Frecuencia de términos")
md(r"""
**Qué se hizo.** Sobre `texto_procesado` (la muestra de 200 000 relatos) se contaron las 20 palabras más frecuentes, en todo el corpus y por clase.

**Por qué.** La guía pide el *top 20* para conocer el vocabulario dominante. Aquí sirve además para responder una pregunta práctica: ¿el vocabulario más frecuente es contenido o es ruido del formulario?
""")
code(r"""
cv = CountVectorizer(min_df=5, token_pattern=r"(?u)\b\w\w+\b")
X = cv.fit_transform(txt.texto_procesado)
vocab = np.array(cv.get_feature_names_out())
y = txt.etiqueta.to_numpy()
df_doc = pd.DataFrame({
    "termino": vocab,
    "frec_total": np.asarray(X.sum(0)).ravel(),
    "docs_0": np.asarray((X[y == 0] > 0).sum(0)).ravel() / (y == 0).sum() * 100,
    "docs_1": np.asarray((X[y == 1] > 0).sum(0)).ravel() / (y == 1).sum() * 100,
})
print(f"Vocabulario (términos en ≥ 5 relatos): {miles(len(vocab))}")

fig, axs = plt.subplots(1, 3, figsize=(14, 5.5))
for ax, (col, titulo, color) in zip(axs, [("frec_total", "Todo el corpus", "#555555"),
                                          ("docs_0", NOMBRE_CLASE[0], COLOR[0]), ("docs_1", NOMBRE_CLASE[1], COLOR[1])]):
    top = df_doc.nlargest(20, col)
    ax.barh(top.termino[::-1], top[col][::-1], color=color)
    ax.set_title(f"Top 20 — {titulo}")
    ax.set_xlabel("Apariciones" if col == "frec_total" else "% de relatos que lo contienen")
plt.tight_layout(); guardar("13_top20_terminos"); plt.show()
""")
md(r"""
**¿De dónde viene el vocabulario más frecuente?** Para comprobar si las palabras más frecuentes son parte de las **fórmulas de apertura y de cierre** del formulario, se cuentan las frases que más se repiten en el texto original (`texto`), por clase.
""")
code(r"""
def frases(t):
    return {re.sub(r"\s+", " ", f).strip(" ,") for f in re.split(r"[.!?\n]+", t.lower()) if len(f.split()) >= 2}

conteo = {0: Counter(), 1: Counter()}
for t, e in zip(txt.texto, txt.etiqueta):
    conteo[e].update(frases(t))
n0, n1 = (txt.etiqueta == 0).sum(), (txt.etiqueta == 1).sum()
fr = pd.DataFrame({"% relatos sin acoso": pd.Series(conteo[0]) / n0 * 100,
                   "% relatos con acoso": pd.Series(conteo[1]) / n1 * 100}).fillna(0)
fr["% total"] = (fr.iloc[:, 0] * n0 + fr.iloc[:, 1] * n1) / (n0 + n1)
fr.sort_values("% total", ascending=False).head(15).round(2)
""")
md(r"""
**Frases plantilla asociadas a una sola clase.** Entre las frases que aparecen en al menos el 1 % de los relatos, se buscan las que están **mucho más presentes en una clase que en la otra** (razón ≥ 5). Una frase de cierre como «me dio mucha cólera pero ya pasó» no describe la situación; si aparece casi solo en una clase, el modelo puede aprenderla como **atajo**.
""")
code(r"""
frec = fr[fr["% total"] >= 1].copy()
frec["razón 0/1"] = (frec.iloc[:, 0] + 0.01) / (frec.iloc[:, 1] + 0.01)
plantilla = frec[(frec["razón 0/1"] >= 5) | (frec["razón 0/1"] <= 0.2)].sort_values("razón 0/1", ascending=False)
display(plantilla.round(2))
# una sola expresión regular con todas las frases: equivale a «contiene alguna de ellas», pero es más rápida
re_plantilla0 = re.compile("|".join(map(re.escape, plantilla.index[plantilla["razón 0/1"] >= 5])))
con_plantilla0 = txt.texto.str.lower().apply(lambda t: re_plantilla0.search(t) is not None)
print(f"Relatos sin acoso que contienen alguna de estas frases: {100 * con_plantilla0[txt.etiqueta == 0].mean():.1f} % "
      f"| relatos con acoso: {100 * con_plantilla0[txt.etiqueta == 1].mean():.1f} %")
""")
code(r"""
# Palabras vacías del dominio: términos presentes en > 8 % de los relatos de AMBAS clases y
# con frecuencia casi igual en las dos (razón entre 0,8 y 1,25): no ayudan a distinguir las
# clases. Se excluyen SOLO de las figuras temáticas (nubes y co-ocurrencia), no del corpus.
# Las negaciones nunca se excluyen (ver sección 7).
razon = (df_doc.docs_1 + 0.01) / (df_doc.docs_0 + 0.01)
NEGACIONES = {"no", "ni", "nada", "nadie", "nunca", "sin", "tampoco", "jamas", "contra"}   # se conservan siempre
VACIAS_DOMINIO = set(df_doc.loc[(df_doc.docs_0 > 8) & (df_doc.docs_1 > 8) & razon.between(0.8, 1.25), "termino"]) - NEGACIONES
print(f"{len(VACIAS_DOMINIO)} palabras vacías del dominio:", ", ".join(sorted(VACIAS_DOMINIO)))
# Para las figuras temáticas se ocultan además las negaciones: son clave para el modelo, pero
# aparecen en la mayoría de relatos de ambas clases y taparían los temas.
OCULTAR_EN_FIGURAS = VACIAS_DOMINIO | NEGACIONES
""")
interp("frecuencia")

# -----------------------------------------------------------------------------
md("## 14. Nubes de palabras por clase")
md(r"""
**Qué se hizo.** Se generó una nube de palabras por clase **excluyendo las palabras vacías del dominio** detectadas arriba y las negaciones, para que se vea el contenido de los relatos y no las fórmulas del formulario.

**Por qué.** La guía recuerda que la nube de palabras no es un mapa de calor, pero que el jurado la espera. Es una vista rápida del tema de cada clase.
""")
code(r"""
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
for ax, c, cmap in zip(axs, (0, 1), ("Blues", "Reds")):
    frec = df_doc.set_index("termino")[f"docs_{c}"]
    frec = frec[~frec.index.isin(OCULTAR_EN_FIGURAS)].nlargest(120)
    wc = WordCloud(width=900, height=500, background_color="white", colormap=cmap, random_state=SEMILLA,
                   prefer_horizontal=0.95).generate_from_frequencies(frec.to_dict())
    ax.imshow(wc, interpolation="bilinear"); ax.axis("off"); ax.set_title(NOMBRE_CLASE[c])
guardar("14_nubes_palabras"); plt.show()
""")
interp("nubes")

# -----------------------------------------------------------------------------
md("## 15. Términos que distinguen las clases")
md(r"""
**Qué se hizo.** Para cada término se calculó el **logaritmo de la razón de probabilidades** (*log-odds ratio*) con una distribución a priori de Dirichlet informativa, estandarizado como puntaje *z* (Jurafsky y Martin, 2026, sección 23.5.1). Este método evita que las palabras muy raras o muy frecuentes aparezcan como las más distintivas solo por azar. Un *z* positivo y alto indica que el término es típico de los relatos con acoso; uno negativo, de los relatos sin acoso. El mapa de calor muestra en qué porcentaje de relatos de cada clase aparece cada término.

**Por qué.** La guía señala que, en clasificación de texto, el mapa de calor debe mostrar **qué palabras pesan más para cada clase**. Este análisis anticipa lo que aprenderá un modelo TF-IDF, y sirve de referencia para comparar después con las explicaciones SHAP de BETO.
""")
code(r"""
c0 = np.asarray(X[y == 0].sum(0)).ravel().astype(float)
c1 = np.asarray(X[y == 1].sum(0)).ravel().astype(float)
a = (c0 + c1) / (c0 + c1).sum() * 500           # previa informativa (alfa0 = 500)
l1 = np.log((c1 + a) / (c1.sum() + a.sum() - c1 - a))
l0 = np.log((c0 + a) / (c0.sum() + a.sum() - c0 - a))
zscore = (l1 - l0) / np.sqrt(1 / (c1 + a) + 1 / (c0 + a))
df_doc["z"] = zscore

top1, top0 = df_doc.nlargest(15, "z"), df_doc.nsmallest(15, "z")
mapa = pd.concat([top1, top0]).set_index("termino")[["docs_0", "docs_1"]]
mapa.columns = ["Sin acoso\n(0)", "Con acoso\n(1)"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 8), gridspec_kw={"width_ratios": [1, 1.3]})
sns.heatmap(mapa, annot=True, fmt=".1f", cmap="Reds", cbar_kws={"label": "% de relatos que contienen el término"}, ax=a1)
a1.axhline(15, color="black", lw=2); a1.set_ylabel(""); a1.set_title("Presencia por clase (%)")
zz = pd.concat([top1, top0]).set_index("termino")["z"]
a2.barh(zz.index[::-1], zz.values[::-1], color=[COLOR[1] if v > 0 else COLOR[0] for v in zz.values[::-1]])
a2.set_xlabel("z del log-odds (positivo → con acoso)"); a2.set_title("Términos más discriminativos")
plt.tight_layout(); guardar("15_terminos_discriminativos", "fig4_terminos_discriminativos", 1.0, 6.2); plt.show()
""")
interp("discriminativos")

# -----------------------------------------------------------------------------
md("## 16. Mapa de calor de co-ocurrencia")
md(r"""
**Qué se hizo.** Se tomaron los 25 términos de contenido más frecuentes en los relatos **con acoso** (sin las palabras vacías del dominio ni las negaciones) y, para cada par, se calculó la **información mutua puntual normalizada** (NPMI) de su aparición en un mismo relato, en cada clase:

$$\mathrm{NPMI}(a,b) = \frac{\log \frac{P(a,b)}{P(a)\,P(b)}}{-\log P(a,b)} \in [-1, 1]$$

Un valor cercano a 1 indica que dos palabras aparecen casi siempre juntas; 0, que se combinan al azar; y un valor negativo, que tienden a excluirse.

**Por qué.** Es el mapa de calor que la guía propone para texto: los bloques rojos revelan **temas**, como el ejemplo «falta» y «agua». Se usa la NPMI y no el conteo bruto porque el conteo solo reflejaría qué palabras son frecuentes, mientras que la NPMI muestra qué palabras van **juntas** más de lo esperable.
""")
code(r"""
def npmi(Xb):
    n = Xb.shape[0]
    co = (Xb.T @ Xb).toarray() / n
    p = np.diag(co).copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.log(co / np.outer(p, p)) / -np.log(co)
    m[co == 0] = -1
    np.fill_diagonal(m, 1)
    return m

cand = df_doc[~df_doc.termino.isin(OCULTAR_EN_FIGURAS)].nlargest(25, "docs_1").termino.tolist()
idx = [cv.vocabulary_[t] for t in cand]
Xb = (X[:, idx] > 0).astype(float)
orden = None
fig, axs = plt.subplots(1, 2, figsize=(17, 7.5))
for ax, c in zip(axs, (1, 0)):
    m = pd.DataFrame(npmi(Xb[y == c]), index=cand, columns=cand)
    if orden is None:   # agrupa términos parecidos (clustering jerárquico de la clase 1)
        from scipy.cluster.hierarchy import linkage, leaves_list
        orden = [cand[i] for i in leaves_list(linkage(1 - m.values[np.triu_indices(len(cand), 1)], "average"))]
    sns.heatmap(m.loc[orden, orden], cmap="RdBu_r", center=0, vmin=-0.4, vmax=0.6, square=True, ax=ax,
                cbar_kws={"label": "NPMI", "shrink": 0.7})
    ax.set_title(f"Co-ocurrencia (NPMI) — {NOMBRE_CLASE[c]}")
plt.tight_layout(); guardar("16_coocurrencia_npmi"); plt.show()
""")
interp("coocurrencia")

# -----------------------------------------------------------------------------
md("## 17. Mapa de calor de similitud coseno entre relatos")
md(r"""
**Qué se hizo.** Cada relato se representó con TF-IDF (unigramas y bigramas de `texto_procesado`). Luego:

1. Se dibujó la matriz de **similitud coseno** entre 60 relatos al azar, 30 de cada clase, ordenados por clase.
2. Para 20 000 relatos se buscó su **vecino más parecido** dentro de la misma submuestra y se contó cuántos superan 0,85, el umbral de casi duplicado que fija la tesis. Como los casi duplicados ya se eliminaron en la limpieza (sección 3b), esta parte sirve de **verificación independiente**: se hace sobre otra muestra y con el vocabulario de la exploración.

**Por qué.** La guía propone este mapa para ver qué documentos se parecen entre sí. Aquí responde dos preguntas clave para el modelado:

- ¿Los relatos de una misma clase son más parecidos entre sí que a los de la otra clase? Si es así, hay señal en el contenido.
- ¿Quedan **casi duplicados** después de la limpieza? Si quedaran, habría que agruparlos antes de dividir los datos, para evitar fuga de información.
""")
code(r"""
tfidf = TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True)
T = tfidf.fit_transform(txt.texto_procesado)

sel = pd.concat([txt[txt.etiqueta == c].sample(30, random_state=SEMILLA) for c in (0, 1)]).index
S = (T[sel] @ T[sel].T).toarray()
fig, ax = plt.subplots(figsize=(7.5, 6.5))
sns.heatmap(S, cmap="Reds", vmin=0, vmax=1, square=True, xticklabels=False, yticklabels=False, ax=ax,
            cbar_kws={"label": "Similitud coseno"})
ax.axhline(30, color="black", lw=1.5); ax.axvline(30, color="black", lw=1.5)
ax.set_title("Similitud coseno entre 60 relatos\n(arriba-izq.: sin acoso · abajo-der.: con acoso)")
guardar("17_similitud_coseno"); plt.show()

intra0, intra1, inter = S[:30, :30][np.triu_indices(30, 1)], S[30:, 30:][np.triu_indices(30, 1)], S[:30, 30:].ravel()
print(f"Similitud media — dentro de 'sin acoso': {intra0.mean():.3f} | dentro de 'con acoso': {intra1.mean():.3f} | entre clases: {inter.mean():.3f}")
""")
code(r"""
sub = txt.sample(20_000, random_state=SEMILLA).index
Ts = T[sub]
mejor, vecino = np.zeros(Ts.shape[0]), np.zeros(Ts.shape[0], dtype=int)
TsT = Ts.T.tocsr()
def bloque_vecino(i):                                  # por bloques para no agotar la memoria
    B = (Ts[i:i + 1000] @ TsT).toarray()
    B[np.arange(B.shape[0]), np.arange(i, i + B.shape[0])] = 0
    vecino[i:i + 1000], mejor[i:i + 1000] = B.argmax(1), B.max(1)
en_hilos(bloque_vecino, range(0, Ts.shape[0], 1000))

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(mejor, bins=50, color="#4C72B0"); ax.axvline(0.85, color="#C44E52", ls="--", label="Umbral 0,85")
ax.set_xlabel("Similitud coseno con el relato más parecido"); ax.set_ylabel("Relatos"); ax.legend()
ax.set_title("¿Cuánto se parece cada relato a su vecino más cercano? (20 000 relatos)")
guardar("17b_vecino_mas_cercano"); plt.show()

casi = mejor >= 0.85
ys = txt.loc[sub, "etiqueta"].to_numpy()
print(f"Relatos con un casi duplicado (coseno ≥ 0,85) dentro de solo 20 000: {casi.sum()} ({100 * casi.mean():.1f} %)")
print(f"De esos pares, con etiquetas distintas: {(ys[casi] != ys[vecino[casi]]).sum()}")
for i in np.where(casi)[0][:2]:
    a_, b_ = txt.loc[sub[i]], txt.loc[sub[vecino[i]]]
    print(f"\n  coseno = {mejor[i]:.2f}\n  [{a_.etiqueta}] {a_.texto[:190]}\n  [{b_.etiqueta}] {b_.texto[:190]}")
""")
interp("coseno")

# -----------------------------------------------------------------------------
md("## 18. Términos sexuales explícitos: ¿basta con buscar palabras?")
md(r"""
**Qué se hizo.** Se definió una **lista preliminar de términos sexuales explícitos**, la misma idea de la *línea base léxica* de la tesis, y se midió en qué porcentaje de relatos de cada clase aparece al menos uno. Con eso se calculó qué tan bien clasificaría la regla «si contiene alguno → acoso».

**Por qué.** La hipótesis HE3 sostiene que BETO supera a la búsqueda de palabras clave, **sobre todo en los relatos sin términos explícitos**. Este análisis cuantifica cuántos relatos con acoso no tienen ninguno de esos términos, y por tanto escaparían a una búsqueda léxica.
""")
code(r"""
EXPLICITOS = ["acoso", "acosar", "acosador", "hostigamiento", "hostigar", "sexual", "sexo", "tocar", "toqueteo", "manosear",
              "besar", "beso", "nalga", "seno", "pecho", "pierna", "intimo", "intima", "desnudo", "pack", "nude",
              "foto intima", "violar", "violacion", "abusar", "abuso", "excitar", "cuerpo"]
patron_exp = re.compile(r"\b(?:" + "|".join(EXPLICITOS) + r")\b")
# Es un indicador del OE1 (matriz de consistencia), así que se calcula con el corpus final COMPLETO;
# basta leer el texto procesado y la etiqueta. La muestra `txt` solo se usa para mostrar ejemplos.
completo = pd.read_csv(FINAL, usecols=["texto_procesado", "etiqueta"])
completo["explicito"] = completo.texto_procesado.str.contains(patron_exp)
txt["explicito"] = txt.texto_procesado.str.contains(patron_exp)
print(f"Corpus final completo: {miles(len(completo))} relatos")

tab = pd.crosstab(completo.etiqueta.map(NOMBRE_CLASE), completo.explicito.map({True: "Con término explícito", False: "Sin término explícito"}),
                  normalize="index").mul(100).round(1)
display(tab)
tp = (completo.explicito & (completo.etiqueta == 1)).sum(); fp = (completo.explicito & (completo.etiqueta == 0)).sum()
fn = (~completo.explicito & (completo.etiqueta == 1)).sum(); tn = (~completo.explicito & (completo.etiqueta == 0)).sum()
prec, rec = tp / (tp + fp), tp / (tp + fn)
f1p = 2 * prec * rec / (prec + rec); f1n = 2 * tn / (2 * tn + fn + fp)
print(f"Regla léxica → precisión = {prec:.3f} | exhaustividad = {rec:.3f} | F1(1) = {f1p:.3f} | macro F1 = {(f1p + f1n) / 2:.3f}")

fig, ax = plt.subplots(figsize=(7, 3))
tab.plot(kind="barh", stacked=True, color=["#8C8C8C", "#DD8452"], ax=ax)
ax.set_xlabel("% de relatos"); ax.set_ylabel(""); ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
ax.set_title("Presencia de términos explícitos por clase")
guardar("18_terminos_explicitos", "fig4_terminos_explicitos", 0.8); plt.show()

print("\nRelatos CON acoso SIN términos explícitos (los que la búsqueda léxica no ve):")
for t in txt[(txt.etiqueta == 1) & ~txt.explicito].texto.sample(3, random_state=SEMILLA):
    print("  •", t[:230])
del completo
""")
interp("explicitos")

# -----------------------------------------------------------------------------
md("## 19. Síntesis y decisiones para el modelado")
interp("sintesis")
md(r"""
---
**Archivos generados por este cuaderno:** figuras en `resultados/02_eda/figuras/` (PNG a 300 ppp; las que van en el capítulo IV, además en PDF vectorial). **Por la limpieza:** `corpus/limpio/` y `resultados/01_limpieza/`.

**Referencias citadas en el cuaderno**
- Escobar Mercado, M., Gil, E. y Calvo López, C. (2022). Análisis de la dinámica, la estructura y el contenido de los mensajes de Twitter: Violencia sexual en #Cuéntalo. *EMPIRIA. Revista de Metodología de Ciencias Sociales*, (53), 89–119. https://doi.org/10.5944/empiria.53.2022.32614
- Gorissen, M., van den Berg, C. J. W., Ruiter, S. y Bijleveld, C. C. J. H. (2023). Sharing unwanted sexual experiences online: A cross-platform analysis of disclosures before, during and after the #MeToo movement. *Computers in Human Behavior, 144*, Artículo 107724. https://doi.org/10.1016/j.chb.2023.107724
- Imbaquinga Guaña, J. R. y Lara Anago, N. A. (2025). *Modelo para la detección y prevención de cibergrooming y cibersexting utilizando algoritmos de procesamiento de lenguaje natural y técnicas de clasificación en aprendizaje automático* [Tesis de grado, Universidad de las Fuerzas Armadas ESPE]. https://repositorio.espe.edu.ec/handle/21000/61636
- Jurafsky, D. y Martin, J. H. (2026). *Speech and language processing* (3.ª ed., borrador del 19 de agosto de 2026). Stanford University. https://web.stanford.edu/~jurafsky/slp3/
- Kapoor, S. y Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), Artículo 100804. https://doi.org/10.1016/j.patter.2023.100804
- Kharitonova, K., Pérez-Fernández, D., Gutiérrez-Hernando, J., Gutiérrez-Fandiño, A., Callejas, Z. y Griol, D. (2025). EsCorpiusBias: The contextual annotation and transformer-based detection of racism and sexism in Spanish dialogue. *Future Internet, 17*(8), Artículo 340. https://doi.org/10.3390/fi17080340
- Mohammadi, H., Giachanou, A. y Bagheri, A. (2024). A transparent pipeline for identifying sexism in social media: Combining explainability with model prediction. *Applied Sciences, 14*(19), Artículo 8620. https://doi.org/10.3390/app14198620
- Wijaya, I. D., Putrada, A. G. y Oktaria, D. (2022). Overcoming data imbalance problems in sexual harassment classification with SMOTE. *International Journal on Information and Communication Technology, 8*(1), 20–29. https://doi.org/10.21108/ijoict.v8i1.622
""")

nb = nbf.v4.new_notebook()
nb.cells = celdas
nb.metadata["kernelspec"] = {"display_name": "Python 3 (tesis)", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
SALIDA.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, SALIDA)
print("Cuaderno escrito:", SALIDA, "| celdas:", len(celdas))
