"""Construye notebooks/03_discusion.ipynb: resultados, discusión con los antecedentes, aportes y conclusiones.

Uso: python scripts/construir_notebook_disc.py SALIDA.ipynb

El cuaderno no entrena nada: lee los resultados de los pasos 1 a 6 y de los cuadernos 01 y 02
(ejecute antes el cuaderno 02, que escribe resultados/03_experimentos/comparaciones_m_estrella.csv).
Las cifras que el texto cita se comprueban al final con los datos (sección 8), para que el texto
y los resultados no se contradigan si el procedimiento se vuelve a ejecutar.
"""
import sys
from pathlib import Path

import nbformat as nbf

SALIDA = Path(sys.argv[1])
celdas = []


def md(t):
    celdas.append(nbf.v4.new_markdown_cell(t.strip("\n")))


def code(t):
    celdas.append(nbf.v4.new_code_cell(t.strip("\n")))


md(r"""
# Resultados y discusión: comparación con los antecedentes, aportes y conclusiones

**Tesis:** *Modelo BETO con ajuste fino para la clasificación binaria de acoso sexual en relatos de estudiantes de la UNSAAC*
**Autora:** Pamela Diaz Misme · **Asesor:** Mgt. Raúl Huillca Huallparimachi

Este cuaderno acompaña al **capítulo V** de la tesis. Reúne los resultados de los cuadernos 01 (limpieza y análisis exploratorio) y 02 (experimentación), los organiza por objetivo e hipótesis y los **compara con los antecedentes del capítulo II**. Termina con los aportes, las limitaciones y las conclusiones.

> **Corpus simulado.** Todos los resultados provienen de un corpus **simulado** que reproduce la estructura del formulario de recolección. Validan el procedimiento, pero **no** miden la prevalencia del acoso en la UNSAAC ni anticipan el desempeño con relatos reales. Por eso la discusión compara sobre todo **procedimientos y patrones**, no cifras: las métricas de los antecedentes corresponden a otras tareas, otros datos y otras formas de evaluar.

| Sección | Contenido |
|---|---|
| 1 | Resultados por objetivo e hipótesis |
| 2 | Comparación general con los antecedentes |
| 3 | Discusión: BETO frente a los modelos clásicos |
| 4 | Discusión: términos explícitos y línea base léxica |
| 5 | Discusión: desbalance, fuga de información y calidad de las etiquetas |
| 6 | Aportes y limitaciones |
| 7 | Conclusiones |
| 8 | Comprobación de las cifras citadas |

**Cómo se reproduce.** Se ejecuta después de los cuadernos 01 y 02 (`python scripts/ejecutar_cuadernos.py` los ejecuta en orden). Tarda menos de un minuto.
""")

md("## 0. Configuración")
code(r"""
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
warnings.filterwarnings("ignore", category=FutureWarning)

RAIZ = Path.cwd() if (Path.cwd() / "corpus").exists() else Path.cwd().parent
sys.path.insert(0, str(RAIZ / "scripts"))
from comun_experimentos import metricas, cargar, linea_lexica, PART, RES
from figuras_tesis import exportar_tesis, renombrar

FIG = RAIZ / "resultados" / "04_discusion" / "figuras"; FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.titleweight": "bold", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

def guardar(n, tesis=None, ancho=1.0, alto=None):
    # PNG a 300 ppp para el cuaderno y, si la figura va en la tesis, PDF vectorial a su tamaño en la página
    plt.savefig(FIG / f"{n}.png")
    if tesis:
        exportar_tesis(plt.gcf(), FIG / "tesis" / f"{tesis}.pdf", ancho, alto)

color = lambda c: "#C44E52" if c.startswith("BETO") else ("#8C8C8C" if c in ("Mayoritaria", "Léxica", "Longitud") else "#4C72B0")
miles = lambda n: f"{n:,.0f}".replace(",", " ")
nombre = lambda k: renombrar(k).replace("Lexica", "Línea base léxica")

# Resultados de los pasos anteriores
rp = json.loads((PART / "particion_resumen.json").read_text(encoding="utf-8"))
cd = json.loads((RAIZ / "resultados" / "01_limpieza" / "casi_duplicados_resumen.json").read_text(encoding="utf-8"))
rl = json.loads((RAIZ / "resultados" / "01_limpieza" / "resumen_limpieza.json").read_text(encoding="utf-8"))
res_te = pd.read_csv(RES / "resultados_prueba.csv", index_col=0)
hip = pd.read_csv(RES / "contraste_hipotesis.csv")
comp = pd.read_csv(RES / "comparaciones_m_estrella.csv")
tiempos = json.loads((RES / "clasicos" / "tiempos_y_parametros.json").read_text(encoding="utf-8"))

# Predicciones en la prueba (las mismas del cuaderno 02)
pc = pd.read_csv(RES / "clasicos" / "predicciones_prueba.csv.gz")
assert (pd.read_csv(RES / "beto" / "ids_prueba.csv").id_relato.values == pc.id_relato.values).all()
y = pc.etiqueta.to_numpy()
PRED = {c[:-5].replace("Lexica", "Léxica"): pc[c].to_numpy() for c in pc.columns if c.endswith("_pred")}
PROB = {}
for c in ("sin_tratamiento", "ponderacion"):
    z = np.load(RES / "beto" / f"predicciones_{c}.npz")
    PROB[f"BETO_{c}"] = z["prueba"]; PRED[f"BETO_{c}"] = (z["prueba"] >= 0.5).astype(int)
    if c == "ponderacion":
        AMB = z["ambiguos"]; T_BETO = float(z["segundos_entrenamiento"])
M = "BETO_ponderacion"                                   # m*, elegida en la validación cruzada (cuaderno 02)
explicito = PRED["Léxica"] == 1                          # contiene algún término de la lista léxica
cv_beto = pd.read_csv(RES / "beto" / "cv_resultados.csv").groupby("config").macro_f1.mean()
corpus = cargar(columnas=("texto_procesado", "etiqueta"))   # corpus final, para los indicadores del OE1
EXPL_CORPUS = 100 * linea_lexica(corpus.texto_procesado[corpus.etiqueta == 1], rp["lista_lexica"]).mean()
EXCLUSION = 100 * (1 - cd["conservados"] / rl["filas_originales"])
from sklearn.metrics import f1_score
sin = ~explicito                                         # relatos de prueba sin términos explícitos (ambas clases)
MF_SIN = {k: f1_score(y[sin], PRED[k][sin], average="macro") for k in (M, "Léxica", "NB_smote")}
_rng = np.random.default_rng(42); _ys, _ms, _ls = y[sin], PRED[M][sin], PRED["Léxica"][sin]
_d = []
for _ in range(1000):
    _i = _rng.integers(0, len(_ys), len(_ys))
    _d.append(f1_score(_ys[_i], _ms[_i], average="macro") - f1_score(_ys[_i], _ls[_i], average="macro"))
IC_SIN = np.percentile(_d, [2.5, 97.5])
print(f"Macro F1 en los {miles(sin.sum())} relatos de prueba sin términos explícitos: m* = {MF_SIN[M]:.3f} | léxica = {MF_SIN['Léxica']:.3f} | "
      f"Δ = {MF_SIN[M] - MF_SIN['Léxica']:+.3f}, IC 95 % [{IC_SIN[0]:+.3f}, {IC_SIN[1]:+.3f}]")
print("Relatos de prueba:", len(y), "| con acoso:", int(y.sum()), "| m* =", M)
""")

# --------------------------------------------------------------------------- 1
md("## 1. Resultados por objetivo e hipótesis")
md(r"""
**Qué se hizo.** Se reunieron, para cada objetivo específico y cada hipótesis, el indicador que fija el capítulo III y el resultado obtenido con el corpus simulado.

**Por qué.** Los capítulos III y IV presentan los resultados en el orden en que se producen (limpieza, modelado, prueba). Para discutirlos conviene verlos en el orden de las preguntas de la investigación.
""")
code(r"""
mm = metricas(y, PRED[M]); ml = metricas(y, PRED["Léxica"])
fila = lambda h: hip.set_index("Hipótesis").loc[h]
objetivos = pd.DataFrame([
    {"Objetivo / hipótesis": "OE1 · Caracterizar los relatos",
     "Resultado con el corpus simulado": f"tasa de exclusión {EXCLUSION:.1f} % ({miles(rl['filas_originales'])} respuestas → {miles(cd['conservados'])} relatos anonimizados); "
        f"{rp['pct_positivos']['corpus']:.1f} % con acoso; {EXPL_CORPUS:.1f} % de los relatos con acoso tiene algún término explícito",
     "Estado": "Procedimiento validado; la anotación real queda pendiente"},
    {"Objetivo / hipótesis": "HE1 · Acuerdo entre anotadores (κ ≥ 0,61)",
     "Resultado con el corpus simulado": fila("HE1")["Resultado"], "Estado": fila("HE1")["Decisión"]},
    {"Objetivo / hipótesis": "OE2 · Diseñar el modelo BETO",
     "Resultado con el corpus simulado": f"m* = BETO con ponderación de clases, elegido en validación cruzada de 5 pliegues entre 11 configuraciones; macro F1 de validación {cv_beto['ponderacion']:.4f}",
     "Estado": "Cumplido con el corpus simulado"},
    {"Objetivo / hipótesis": "HE2 · La ponderación aumenta la exhaustividad de BETO",
     "Resultado con el corpus simulado": fila("HE2")["Resultado"], "Estado": fila("HE2")["Decisión"]},
    {"Objetivo / hipótesis": "OE3 · Medir la mejora frente a la línea léxica",
     "Resultado con el corpus simulado": f"macro F1 {mm['macro_f1']:.3f} frente a {ml['macro_f1']:.3f}; exhaustividad {mm['exhaustividad']:.3f} frente a {ml['exhaustividad']:.3f}",
     "Estado": "Cumplido con el corpus simulado"},
    {"Objetivo / hipótesis": "Hipótesis general · m* supera a la línea léxica",
     "Resultado con el corpus simulado": fila("General")["Resultado"], "Estado": fila("General")["Decisión"]},
    {"Objetivo / hipótesis": "HE3 · m* detecta acoso sin términos explícitos",
     "Resultado con el corpus simulado": fila("HE3")["Resultado"] + f"; macro F1 sin términos {MF_SIN[M]:.3f} vs {MF_SIN['Léxica']:.3f}", "Estado": fila("HE3")["Decisión"]},
    {"Objetivo / hipótesis": "Control · Reproducibilidad",
     "Resultado con el corpus simulado": "Reejecución completa: resultados idénticos salvo BETO en GPU (macro F1 ± 0,0001); ver capítulo IV",
     "Estado": "Comprobada"},
]).set_index("Objetivo / hipótesis")
objetivos.to_csv(RAIZ / "resultados" / "04_discusion" / "resultados_por_objetivo.csv")
objetivos
""")
md(r"""
> **Interpretación.** Con el corpus simulado, el procedimiento de las tres fases funciona de principio a fin. Se rechaza la hipótesis nula general y se aceptan HE2 y HE3. HE1 no puede contrastarse porque el corpus trae una sola etiqueta por relato. El objetivo OE1 queda validado como **procedimiento**: la caracterización real depende de la anotación de los relatos que se recojan.
""")

# --------------------------------------------------------------------------- 2
md("## 2. Comparación general con los antecedentes")
md(r"""
**Qué se hizo.** Se resumieron, para los antecedentes que entrenan o evalúan un clasificador, el tipo de texto, el idioma, los modelos comparados, cómo se evaluaron y su resultado principal, tal como se describen en el capítulo II. Se añadió una fila con este estudio.

**Por qué.** La tabla muestra en qué se parece y en qué se diferencia esta investigación. **Las cifras de la última columna no son comparables entre sí**: miden tareas distintas (tipo de acoso, sexismo, grooming, revelaciones), con métricas distintas (AUC, F1 ponderado, F1 macro) y en datos distintos.
""")
code(r"""
antecedentes = pd.DataFrame([
    ["Gorissen et al. (2023)", "Mensajes públicos en redes", "Neerlandés", "Clasificador binario supervisado", "Revisión de falsos negativos; κ = 0,878 entre anotadores", "2927 revelaciones identificadas"],
    ["Wijaya et al. (2022)", "Relatos de acoso académico (web)", "Inglés", "Naïve Bayes y KNN con TF-IDF y SMOTE", "SMOTE ubicado antes de separar la prueba", "AUC de 0,95 (tipo de acoso)"],
    ["Mohammadi et al. (2024)", "Publicaciones de Gab y Reddit", "Inglés", "BERT + CNN frente a sus componentes y regresión logística", "Métricas que parecen ponderadas por clase", "F1 de 0,76 (sexismo)"],
    ["Kharitonova et al. (2025)", "Diálogos de un foro", "Español", "BETO frente a regresión logística y n-gramas", "McNemar sobre unos 200 diálogos; κ = 0,55 en sexismo", "BETO con el mayor F1, sin diferencias significativas"],
    ["Escobar et al. (2022)", "Tuits con #Cuéntalo", "Español", "Clasificador por frecuencia de palabras (WordStat) y LDA", "No reporta la precisión del clasificador", "32 % de mensajes con agresiones sexuales"],
    ["Imbaquinga y Lara (2025)", "Mensajes de chat (Perverted-Justice)", "Inglés", "MiniLM + SMOTE + LightGBM; prototipo web", "Etiqueta según el autor; división de datos no descrita", "F1 macro de 96,16 % (grooming)"],
    ["Este estudio (corpus simulado)", "Relatos de estudiantes (formulario)", "Español",
     "BETO frente a RL, SVM y Naïve Bayes con TF-IDF, y tres líneas base",
     "Casi duplicados eliminados antes de dividir; prueba única; McNemar + bootstrap + Holm",
     f"macro F1 de {metricas(y, PRED[M])['macro_f1']:.3f}; empate con los modelos clásicos"],
], columns=["Estudio", "Textos", "Idioma", "Modelos", "Evaluación", "Resultado principal (no comparable)"]).set_index("Estudio")
antecedentes.to_csv(RAIZ / "resultados" / "04_discusion" / "comparacion_antecedentes.csv")
antecedentes
""")
md(r"""
> **Interpretación.** Este estudio comparte con Kharitonova et al. (2025) el idioma, el modelo y el uso de la prueba de McNemar para contrastar las diferencias, y con Gorissen et al. (2023) la tarea binaria sobre una experiencia personal. Se diferencia de todos en el tipo de texto (relatos de estudiantes aportados mediante un formulario, no publicaciones ni mensajes) y en el control de la evaluación: la fuga de información se trata antes de dividir los datos y cada diferencia entre modelos se acompaña de su intervalo de confianza y de su prueba pareada.
""")

# --------------------------------------------------------------------------- 3
md("## 3. Discusión: BETO frente a los modelos clásicos")
md(r"""
**Qué se hizo.** Se graficó la diferencia de macro F1 entre $m^{*}$ y cada uno de los demás modelos, con su intervalo de confianza del 95 % por *bootstrap* pareado (calculado en el cuaderno 02).

**Por qué.** Es la comparación central de los antecedentes: Hasan et al. (2023) señalan, a partir de estudios previos, que el aprendizaje profundo supera a los modelos tradicionales cuando hay muchos datos; Mohammadi et al. (2024) obtuvieron con BERT y una red convolucional un F1 mayor que con la regresión logística, y Kharitonova et al. (2025) encontraron que BETO tenía el mayor F1, pero sin diferencias significativas.
""")
code(r"""
c = comp.copy()
c["modelo"] = c["comparación"].str.split(" vs ").str[1]
c["base"] = c["modelo"].isin(["Mayoritaria", "Léxica", "Longitud"])
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.4]})
for ax, sub, tit in ((axs[0], c[c.base], "Frente a las líneas base"), (axs[1], c[~c.base], "Frente a los modelos entrenados (eje ampliado)")):
    sub = sub.sort_values("Δ macro F1")
    yy = np.arange(len(sub))
    ax.errorbar(sub["Δ macro F1"], yy, xerr=[sub["Δ macro F1"] - sub.IC_inf, sub.IC_sup - sub["Δ macro F1"]],
                fmt="o", color="black", ecolor="black", capsize=3, ms=5)
    for i, (k, d) in enumerate(zip(sub.modelo, sub["Δ macro F1"])):
        ax.plot(d, i, "o", color=color(k), ms=7, zorder=3)
    ax.axvline(0, color="#C44E52", lw=1, ls="--")
    ax.set_yticks(yy); ax.set_yticklabels([nombre(k) for k in sub.modelo])
    ax.set_xlabel("Δ macro F1 (m* − modelo), IC 95 %"); ax.set_title(tit)
axs[0].set_xlim(0, None)
plt.tight_layout(); guardar("01_diferencias_m_estrella", "fig5_diferencias", 1.0, 3.4); plt.show()
cl = c[~c.base]
print(f"Frente a los modelos entrenados: Δ entre {cl['Δ macro F1'].min():+.4f} y {cl['Δ macro F1'].max():+.4f}; "
      f"todos los IC contienen el 0: {((cl.IC_inf <= 0) & (cl.IC_sup >= 0)).all()}; p Holm mínimo = {cl['p Holm'].min():.3f}")
print(f"Frente a las líneas base: Δ entre {c[c.base]['Δ macro F1'].min():+.4f} y {c[c.base]['Δ macro F1'].max():+.4f}; p Holm < 0,001: {(c[c.base]['p Holm'] < 0.001).all()}")
print(f"Entrenamiento de BETO: {T_BETO / 60:.0f} min en GPU | modelos clásicos: {tiempos['vectorizacion_s']:.0f} s de TF-IDF + "
      f"{min(v['entrenamiento_s'] for k, v in tiempos.items() if isinstance(v, dict)):.1f}–{max(v['entrenamiento_s'] for k, v in tiempos.items() if isinstance(v, dict)):.1f} s de ajuste en CPU")
""")
md(r"""
> **Interpretación.**
>
> - **Coincidencia con Kharitonova et al. (2025).** Como en su estudio, BETO no se distingue estadísticamente de los modelos clásicos: frente a los nueve modelos clásicos y a BETO sin tratamiento, el intervalo de la diferencia contiene el cero y el valor *p* ajustado no baja de 0,9. La causa probable es distinta. Ellos la atribuyen al tamaño moderado de sus datos de evaluación, mientras que aquí la prueba tiene 114 244 relatos, de modo que el empate no se explica por falta de potencia, sino por el techo común que imponen las etiquetas inconsistentes (sección 5).
> - **Contraste con Hasan et al. (2023) y Mohammadi et al. (2024).** Con 50 000 relatos de modelado, BETO no superó a los modelos clásicos, a diferencia de lo que esas fuentes describen. No es una contradicción: el corpus simulado se construye combinando situaciones y frases que se repiten, de modo que la frecuencia de las palabras basta para separar las clases casi tan bien como el contexto. Con relatos reales, más variados, la ventaja de un modelo contextual podría aparecer o no, y debe comprobarse con el mismo procedimiento.
> - **Costo.** A igual macro F1, BETO necesitó unos 22 minutos de GPU por configuración y los modelos clásicos menos de 20 segundos en CPU. La ventaja práctica observada de BETO con ponderación es su exhaustividad del 99,9 % y una probabilidad que refleja la incertidumbre en los relatos ambiguos.
""")

# --------------------------------------------------------------------------- 4
md("## 4. Discusión: términos explícitos y línea base léxica")
md(r"""
**Qué se hizo.** Se dividió la prueba según el relato contenga o no algún término de la lista léxica, y se calcularon para cada modelo la exhaustividad en los relatos con acoso y la tasa de falsos positivos en los relatos sin acoso.

**Por qué.** Kharitonova et al. (2025) observaron que sus modelos dependían mucho de las palabras explícitas, y Escobar et al. (2022) clasificaron los testimonios de #Cuéntalo con un modelo basado en la frecuencia de las palabras. La hipótesis HE3 pregunta justamente si BETO reconoce el acoso que se cuenta sin esas palabras.
""")
code(r"""
modelos = [M, "BETO_sin_tratamiento", "SVM_ponderacion", "NB_smote", "RL_sin_tratamiento", "Léxica"]
filas = []
for k in modelos:
    p = PRED[k]
    filas.append({"modelo": k,
                  "exhaustividad con términos": p[(y == 1) & explicito].mean(), "exhaustividad sin términos": p[(y == 1) & ~explicito].mean(),
                  "FP con términos": p[(y == 0) & explicito].mean(), "FP sin términos": p[(y == 0) & ~explicito].mean()})
expl = pd.DataFrame(filas).set_index("modelo")
expl.to_csv(RAIZ / "resultados" / "04_discusion" / "terminos_explicitos_por_modelo.csv")
print(f"Relatos con acoso con algún término explícito: {100 * explicito[y == 1].mean():.1f} % | "
      f"relatos sin acoso con algún término explícito: {100 * explicito[y == 0].mean():.1f} %")
display((expl * 100).round(2).rename(columns=lambda s: s + " (%)"))

# Gráfico de puntos: la línea léxica se omite porque sus valores (100 % y 0 %) se deben a su definición
mod_g = [k for k in modelos if k != "Léxica"][::-1]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, (a, b, tit, lab) in zip(axs, [("exhaustividad con términos", "exhaustividad sin términos", "Relatos con acoso", "Exhaustividad (%)"),
                                     ("FP con términos", "FP sin términos", "Relatos sin acoso", "Tasa de falsos positivos (%)")]):
    yy = np.arange(len(mod_g))
    for i, k in enumerate(mod_g):
        ax.plot([100 * expl.loc[k, a], 100 * expl.loc[k, b]], [i, i], color="#BBBBBB", lw=2, zorder=1)
    ax.scatter(100 * expl.loc[mod_g, a], yy, s=60, color="#4C72B0", label="Con términos explícitos", zorder=2)
    ax.scatter(100 * expl.loc[mod_g, b], yy, s=60, color="#DD8452", label="Sin términos explícitos", zorder=2)
    for i, k in enumerate(mod_g):
        ax.annotate(f"{100 * expl.loc[k, b]:.1f}", (100 * expl.loc[k, b], i), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9, color="#A0522D")
    ax.set_yticks(yy); ax.set_yticklabels([nombre(k) for k in mod_g]); ax.set_xlabel(lab); ax.set_title(tit)
    ax.set_ylim(-0.6, len(mod_g) - 0.3)
axs[0].set_xlim(85, 101); axs[1].set_xlim(-0.3, 7)
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
plt.tight_layout(); guardar("02_terminos_explicitos", "fig5_terminos_explicitos", 1.0, 3.0); plt.show()
""")
md(r"""
> **Interpretación.**
>
> - **Todos los modelos entrenados se equivocan sobre todo en los relatos sin términos explícitos.** Cuando el relato con acoso contiene algún término de la lista, todos lo detectan casi siempre. Cuando no lo contiene, la exhaustividad baja al 88,2 % en BETO sin tratamiento y al 93,2 % en Naïve Bayes con SMOTE. Esto coincide con la observación de Kharitonova et al. (2025) de que los modelos se apoyan mucho en las palabras explícitas.
> - **Pero ninguno se limita a buscar palabras.** El 12,3 % de los relatos sin acoso de la prueba contiene algún término de la lista, por ejemplo al mencionar la palabra «acoso» o hablar del cuerpo en otro sentido. La línea léxica los marca todos como acoso; los modelos entrenados, en menos del 0,5 % de los casos. Ese es el error que una búsqueda de palabras clave no puede evitar.
> - **$m^{*}$ mantiene la exhaustividad sin términos explícitos (99,8 %),** a cambio de más falsos positivos en ese grupo (5,9 %). La ponderación de clases desplaza el punto de corte justo donde los modelos dudan: en los relatos que cuentan la situación sin nombrarla.
> - Frente a Escobar et al. (2022), cuyo clasificador se basa en la frecuencia de las palabras y no reporta su precisión, este resultado muestra por qué conviene medir el desempeño por separado en los relatos sin vocabulario explícito.
""")

# --------------------------------------------------------------------------- 5
md("## 5. Discusión: desbalance, fuga de información y calidad de las etiquetas")
md(r"""
**Qué se hizo.** Se reunieron los indicadores de tres decisiones de diseño que responden a problemas observados en los antecedentes: el tratamiento del desbalance, el control de la fuga de información y la consistencia de las etiquetas.
""")
code(r"""
# Desbalance: efecto del tratamiento en la exhaustividad y el macro F1 (prueba)
des = res_te.loc[[k for k in res_te.index if not k in ("Mayoritaria", "Léxica", "Longitud")], ["precisión", "exhaustividad", "macro F1"]]
des.index = [nombre(k) for k in des.index]
n0, n1 = (y == 0).sum(), (y == 1).sum()
print(f"Razón de clases en la prueba: {n0 / n1:.2f} a 1 (Wijaya et al., 2022: 1842 / 211 = {1842 / 211:.2f} a 1)")
display(des.round(4).sort_values("exhaustividad"))

# Fuga de información
v = cd["validacion"]
print(f"Casi duplicados en una muestra de {miles(v['muestra'])} relatos: {v['pct_con_casi_duplicado_antes']:.2f} % antes → {v['pct_con_casi_duplicado_despues']:.2f} % después de eliminarlos")
print(f"Relatos eliminados por casi duplicado: {miles(cd['eliminados_casi_duplicado'])} | por variantes contradictorias: {miles(cd['eliminados_contradictorios'])} | "
      f"variantes máximas de un mismo relato: {cd['max_variantes_de_un_relato']}")

# Calidad de las etiquetas
conf_amb = np.maximum(AMB, 1 - AMB); conf_te = np.maximum(PROB[M], 1 - PROB[M])
ambos = ((PRED[M] != y) & (PRED["NB_smote"] != y)).sum(); err_m = (PRED[M] != y).sum()
print(f"Relatos eliminados porque sus casi duplicados tenían la etiqueta opuesta: {miles(cd['eliminados_contradictorios'])}")
print(f"Errores de m* que también comete NB con SMOTE: {100 * ambos / err_m:.0f} %")
print(f"Relatos ambiguos (información insuficiente): confianza media de m* = {conf_amb.mean():.2f} frente a {conf_te.mean():.2f} en la prueba; "
      f"{100 * ((AMB >= 0.5) & (AMB < 0.6)).mean():.0f} % con probabilidad de acoso entre 0,5 y 0,6")
""")
md(r"""
> **Interpretación.**
>
> - **Desbalance.** Wijaya et al. (2022) trabajaron con un desbalance de casi 9 a 1 (90 % y 10 %), y en su estudio SMOTE elevó la precisión de la clase minoritaria de Naïve Bayes. Aquí el desbalance es moderado (1,55 a 1), y ponderar las clases o aplicar SMOTE no cambia el macro F1, pero sí desplaza el equilibrio hacia la exhaustividad: en BETO pasa de 0,940 a 0,999 (HE2). Para un sistema de apoyo a la revisión, donde perder un caso real es más grave que revisar uno de más, ese desplazamiento es la decisión adecuada. A diferencia de Wijaya et al., aquí SMOTE se aplicó solo con el entrenamiento de cada pliegue.
> - **Fuga de información.** Kapoor y Narayanan (2023) describen cómo la fuga entre entrenamiento y prueba infla las métricas. En el corpus simulado, el 17,8 % de una muestra de relatos tenía un casi duplicado antes de la limpieza y el 0,3 % después. Sin ese paso, variantes de la misma historia habrían quedado a ambos lados de la partición. Es el riesgo que no se puede descartar en Imbaquinga y Lara (2025), que no describen cómo dividieron los mensajes de cada conversación, y en Aguirre et al. (2022), que no describen un conjunto de prueba independiente.
> - **Calidad de las etiquetas.** El techo común de los modelos (macro F1 ≈ 0,967) proviene de relatos casi idénticos etiquetados de forma opuesta, y el 54 % de los errores de $m^{*}$ los comete también Naïve Bayes con SMOTE. Es la otra cara del acuerdo entre anotadores: Gorissen et al. (2023) alcanzaron un kappa de 0,878, mientras que Kharitonova et al. (2025) obtuvieron 0,55 en sexismo. Ríos-Albert et al. (2026) describen «zonas grises» de conductas sutiles que suelen normalizarse, y Dutta et al. (2025) muestran que el sexismo se define y se mide de formas distintas según la disciplina. Esto respalda dos decisiones del diseño: la guía de anotación con la categoría de **información insuficiente**, tomada de Gorissen et al. (2023), y la doble anotación independiente para medir el kappa (HE1).
> - **Relatos ambiguos.** $m^{*}$ asigna a los relatos con información insuficiente probabilidades cercanas a 0,5 y una confianza media mucho menor que en la prueba. Como el prototipo de Imbaquinga y Lara (2025), que asigna niveles de alerta según la probabilidad, el modelo puede derivar a revisión humana los relatos con probabilidad intermedia en lugar de decidir por sí solo.
""")

# --------------------------------------------------------------------------- 6
md("## 6. Aportes y limitaciones")
md(r"""
### Aportes

| Ámbito | Aporte | Relación con los antecedentes |
|---|---|---|
| Científico | Evidencia, aunque con datos simulados, de que el desempeño depende más de la consistencia de las etiquetas que del modelo, y de que los errores se concentran en los relatos sin vocabulario explícito | Amplía la observación de Kharitonova et al. (2025) sobre la dependencia de las palabras explícitas y la ausencia de diferencias significativas |
| Metodológico | Un procedimiento reproducible para textos sensibles: anonimización, eliminación de casi duplicados validada, partición sin fuga, tres líneas base fijadas de antemano y comparación pareada con intervalos y ajuste de Holm | Responde a los problemas de evaluación de Wijaya et al. (2022), Imbaquinga y Lara (2025) y Aguirre et al. (2022), y a los tipos de fuga de Kapoor y Narayanan (2023) |
| Metodológico | Pruebas de atajos (longitud y frases plantilla) y análisis del desempeño según el relato contenga o no términos explícitos | Kapoor y Narayanan (2023) advierten que un atajo puede hacer que una métrica parezca mejor de lo que es; Kharitonova et al. (2025) observaron la dependencia de las palabras explícitas |
| Tecnológico | Código, modelo entrenado, cuadernos y documentación listos para repetirse con los relatos reales en un equipo con una GPU de 4 a 5 GB | Imbaquinga y Lara (2025) muestran que el modelo puede llevarse a un prototipo; este procedimiento deja preparado ese paso |
| Social | Un paso previo hacia una herramienta de apoyo para la revisión de relatos en la UNSAAC, donde casi nadie denuncia | Gutiérrez de Alarcón et al. (2022): solo una de las 117 personas afectadas en la UNSAAC denunció el hecho |

### Limitaciones

- **Corpus simulado.** Sus relatos combinan situaciones y frases que se repiten; las métricas describen la simulación y no anticipan el desempeño real.
- **HE1 no contrastable.** No hay doble anotación independiente en el corpus simulado.
- **Adaptaciones por el tamaño del corpus.** BETO se ajustó con una submuestra de 50 000 relatos, con una sola combinación de hiperparámetros y una sola semilla; la prueba de McNemar 5 × 2 y el prototipo se aplicarán con los relatos reales.
- **Comparación con los antecedentes.** Las métricas publicadas corresponden a otras tareas y otros datos, por lo que la discusión compara procedimientos y patrones, no cifras.
""")

# --------------------------------------------------------------------------- 7
md("## 7. Conclusiones")
md(r"""
Son las mismas conclusiones de la tesis.

1. **Conclusión general.** Se comprobó que la clasificación binaria de acoso sexual en relatos puede automatizarse con BETO mediante un procedimiento de tres fases basado en CRISP-DM: caracterizar y limpiar los relatos, ajustar el modelo y compararlo con clasificadores clásicos en las mismas condiciones, y validarlo una sola vez con relatos que no intervinieron en el entrenamiento. Con el corpus simulado, ese procedimiento funcionó de principio a fin y el modelo obtenido superó a la línea base léxica tanto en macro F1 como en exhaustividad, con diferencias significativas en ambas métricas, por lo que se rechazó la hipótesis nula general y se aceptó la alterna (H<sub>a</sub>). Esta conclusión valida el procedimiento; deberá confirmarse con los relatos reales de estudiantes de la UNSAAC.
2. **Sobre el OE1 (caracterización).** Los relatos se caracterizaron con los indicadores previstos. La limpieza excluyó el 46,7 % de las respuestas, sobre todo por duplicados y casi duplicados, y dejó 571 217 relatos anonimizados, con un 39,3 % de relatos con acoso. Solo el 49,3 % de los relatos con acoso contiene algún término sexual explícito, y los términos que más los distinguen no son sexuales explícitos, sino verbos y sustantivos de interacción entre personas. El análisis también detectó dos atajos, la longitud y las frases plantilla, que se controlaron después. El protocolo de anotación con guía especializada quedó elaborado (Anexo B), pero aún no puede afirmarse que asegure la consistencia del corpus etiquetado: HE1 no pudo contrastarse, porque el acuerdo entre anotadores requiere la doble anotación de los relatos reales.
3. **Sobre el OE2 (diseño).** El modelo se diseñó e implementó como un ajuste fino de BETO con ponderación de clases, elegido entre 11 configuraciones mediante validación cruzada de cinco pliegues (macro F1 de 0,9676). El tratamiento del desbalance elevó su exhaustividad en la prueba de 0,940 a 0,999 sin cambiar el macro F1, por lo que se aceptó HE2 (H<sub>a2</sub>). El diseño es reproducible: al ejecutarlo de nuevo desde cero, los resultados coincidieron, salvo diferencias de BETO en la GPU de hasta 0,0001 en el macro F1.
4. **Sobre el OE3 (validación).** En la evaluación comparativa, el modelo ajustado mejoró el macro F1 en 0,277 frente a la línea base léxica (0,967 frente a 0,690) y la exhaustividad en 0,507 (0,999 frente a 0,492). En los relatos sin términos explícitos la mejora fue aún mayor: detectó el 99,8 % de los casos de acoso, donde la línea léxica no detecta ninguno, y alcanzó un macro F1 de 0,948 frente a 0,421, con p < 0,001; por ello se aceptó HE3 (H<sub>a3</sub>). Su principal error son los falsos positivos (3 607, frente a 45 falsos negativos), concentrados en los relatos sin términos explícitos. La implementación en el prototipo y la verificación de sus requisitos quedan para el modelo entrenado con los relatos reales.
5. **Frente a los antecedentes.** Como en Kharitonova et al. (2025), BETO no se diferenció significativamente de los modelos clásicos con TF-IDF, que obtuvieron el mismo macro F1 con un costo computacional mucho menor; aquí la causa fue la inconsistencia de las etiquetas y no el tamaño de la prueba. La ventaja del aprendizaje profundo que describen Hasan et al. (2023) y Mohammadi et al. (2024) no se observó con relatos simulados y deberá comprobarse con relatos reales.
6. **Sobre los términos explícitos.** Se comprobó que todos los modelos se equivocaron sobre todo en los relatos que cuentan el acoso sin nombrarlo, pero ninguno se limitó a buscar palabras: rechazaron casi todos los relatos sin acoso que contenían términos de la lista, que una búsqueda de palabras clave habría marcado como acoso.
7. **Sobre la anotación.** La calidad de la anotación limitó el desempeño más que el modelo: el techo común de todos los modelos se debió a etiquetas contradictorias en relatos casi idénticos. Por ello se concluyó que la guía de anotación, la categoría de información insuficiente y la doble anotación independiente son tan importantes como el ajuste del modelo.
8. **Aporte.** La investigación dejó un procedimiento reproducible y documentado para clasificar relatos sensibles en español, y preparó un modelo BETO que, validado con relatos reales, podrá integrarse en un prototipo de apoyo a la revisión humana en la UNSAAC, donde menos del 1 % de quienes vivieron hostigamiento sexual lo denunció (Gutiérrez de Alarcón et al., 2022).
""")

# --------------------------------------------------------------------------- 8
md("## 8. Comprobación de las cifras citadas")
md(r"""
Las interpretaciones de este cuaderno y el capítulo V citan cifras concretas. Esta celda las recalcula con los datos y se detiene si alguna ya no coincide, por ejemplo después de volver a entrenar BETO.
""")
code(r"""
r = lambda v, d: round(float(v), d)
cl = comp[~comp["comparación"].str.split(" vs ").str[1].isin(["Mayoritaria", "Léxica", "Longitud"])]
hg = comp[comp["comparación"].str.endswith("vs Léxica")].iloc[0]
citadas = {
    "macro F1 de m*": (r(metricas(y, PRED[M])["macro_f1"], 3), 0.967),
    "Δ macro F1 m* − léxica": (r(hg["Δ macro F1"], 3), 0.277),
    "p Holm mínimo frente a los clásicos ≥ 0,9": (bool(cl["p Holm"].min() >= 0.9), True),
    "todos los IC frente a los clásicos contienen 0": (bool(((cl.IC_inf <= 0) & (cl.IC_sup >= 0)).all()), True),
    "exhaustividad BETO sin tratamiento": (r(metricas(y, PRED["BETO_sin_tratamiento"])["exhaustividad"], 3), 0.940),
    "exhaustividad m*": (r(metricas(y, PRED[M])["exhaustividad"], 3), 0.999),
    "exhaustividad sin términos: BETO sin tratamiento (%)": (r(100 * expl.loc["BETO_sin_tratamiento", "exhaustividad sin términos"], 1), 88.2),
    "exhaustividad sin términos: NB con SMOTE (%)": (r(100 * expl.loc["NB_smote", "exhaustividad sin términos"], 1), 93.2),
    "exhaustividad sin términos: m* (%)": (r(100 * expl.loc[M, "exhaustividad sin términos"], 1), 99.8),
    "FP sin términos: m* (%)": (r(100 * expl.loc[M, "FP sin términos"], 1), 5.9),
    "FP con términos < 0,5 % en los modelos entrenados": (bool((expl.drop(index="Léxica")["FP con términos"] < 0.005).all()), True),
    "relatos sin acoso con términos (%)": (r(100 * explicito[y == 0].mean(), 1), 12.3),
    "razón de clases": (r(n0 / n1, 2), 1.55),
    "casi duplicados antes / después (%)": ((r(v["pct_con_casi_duplicado_antes"], 1), r(v["pct_con_casi_duplicado_despues"], 1)), (17.8, 0.3)),
    "errores de m* compartidos con NB con SMOTE (%)": (round(100 * ambos / err_m), 54),
    "entrenamiento de BETO (min)": (round(T_BETO / 60), 22),
    "respuestas y relatos finales": ((rl["filas_originales"], cd["conservados"]), (1070832, 571217)),
    "casi duplicados retirados (incluye contradictorios)": (cd["eliminados_casi_duplicado"] + cd["eliminados_contradictorios"], 290050),
    "macro F1 de la línea léxica": (r(metricas(y, PRED["Léxica"])["macro_f1"], 3), 0.690),
    "exhaustividad SVM sin tratamiento / con ponderación": ((r(metricas(y, PRED["SVM_sin_tratamiento"])["exhaustividad"], 3), r(metricas(y, PRED["SVM_ponderacion"])["exhaustividad"], 3)), (0.960, 0.982)),
    "confianza media de m* en ambiguos / prueba": ((r(conf_amb.mean(), 2), r(conf_te.mean(), 2)), (0.58, 0.97)),
    "relatos por grupo (acoso con/sin términos, sin acoso con/sin términos)": ((int(((y == 1) & explicito).sum()), int(((y == 1) & ~explicito).sum()), int(((y == 0) & explicito).sum()), int(((y == 0) & ~explicito).sum())), (22049, 22803, 8548, 60844)),
    "tasa de exclusión (%)": (r(EXCLUSION, 1), 46.7),
    "relatos con acoso con términos explícitos en el corpus (%)": (r(EXPL_CORPUS, 1), 49.3),
    "relatos con acoso en el corpus (%)": (r(rp["pct_positivos"]["corpus"], 1), 39.3),
    "macro F1 de validación de m*": (r(cv_beto["ponderacion"], 4), 0.9676),
    "Δ exhaustividad m* − léxica": (r(metricas(y, PRED[M])["exhaustividad"] - metricas(y, PRED["Léxica"])["exhaustividad"], 3), 0.507),
    "macro F1 sin términos: m* / léxica": ((r(MF_SIN[M], 3), r(MF_SIN["Léxica"], 3)), (0.948, 0.421)),
    "Δ macro F1 sin términos e IC (cap. IV)": ((r(MF_SIN[M] - MF_SIN["Léxica"], 3), r(IC_SIN[0], 3), r(IC_SIN[1], 3)), (0.527, 0.525, 0.529)),
    "falsos negativos / positivos de m*": ((int(((PRED[M] == 0) & (y == 1)).sum()), int(((PRED[M] == 1) & (y == 0)).sum())), (45, 3607)),
    "configuraciones entrenables": (int(len([k for k in PRED if k not in ("Mayoritaria", "Léxica", "Longitud")])), 11),
}
tabla = pd.DataFrame([{"cifra": k, "calculada": v[0], "citada": v[1], "coincide": v[0] == v[1]} for k, v in citadas.items()])
display(tabla)
assert tabla.coincide.all(), "Alguna cifra citada ya no coincide con los datos: actualice el texto del cuaderno y del capítulo V"
print("Todas las cifras citadas coinciden con los datos.")
""")

md(r"""
## Referencias

- Aguirre Soto, J., Ávila Gonzales, H. y Bravo Saines, V. (2022). Uso de una herramienta de NLP aplicada a la detección del ciberacoso en Twitter. *Innovación y Software, 3*(2), 81–90. https://n2t.net/ark:/42411/s9/a65
- Dutta, A., Banducci, S. y Camargo, C. Q. (2025). Divided by discipline? A systematic literature review on the quantification of online sexism and misogyny using a semi-automated approach. *Scientometrics, 130*(9), 4915–4971. https://doi.org/10.1007/s11192-025-05410-2
- Escobar Mercado, M., Gil, E. y Calvo López, C. (2022). Análisis de la dinámica, la estructura y el contenido de los mensajes de Twitter: Violencia sexual en #Cuéntalo. *EMPIRIA. Revista de Metodología de Ciencias Sociales*, (53), 89–119. https://doi.org/10.5944/empiria.53.2022.32614
- Gorissen, M., van den Berg, C. J. W., Ruiter, S. y Bijleveld, C. C. J. H. (2023). Sharing unwanted sexual experiences online: A cross-platform analysis of disclosures before, during and after the #MeToo movement. *Computers in Human Behavior, 144*, Artículo 107724. https://doi.org/10.1016/j.chb.2023.107724
- Gutiérrez de Alarcón, R. D., Cuadra Moreno, M. L., Solano Coello, M. E., Paz Muro, E. S., Tapia Sánchez, C. D., Gutiérrez Alarcón, H. R. y Valencia Blanco, D. S. (2022). Prevalencia, reacciones y efectos del hostigamiento sexual en dos universidades públicas del Perú. *Revista de Investigación Estadística, 4*(1), 36–46. https://revistas.unitru.edu.pe/index.php/REDIES/article/view/4382
- Hasan, M. T., Hossain, M. A. E., Mukta, M. S. H., Akter, A., Ahmed, M. y Islam, S. (2023). A review on deep-learning-based cyberbullying detection. *Future Internet, 15*(5), Artículo 179. https://doi.org/10.3390/fi15050179
- Imbaquinga Guaña, J. R. y Lara Anago, N. A. (2025). *Modelo para la detección y prevención de cibergrooming y cibersexting utilizando algoritmos de procesamiento de lenguaje natural y técnicas de clasificación en aprendizaje automático* [Tesis de grado, Universidad de las Fuerzas Armadas ESPE]. https://repositorio.espe.edu.ec/handle/21000/61636
- Kapoor, S. y Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), Artículo 100804. https://doi.org/10.1016/j.patter.2023.100804
- Kharitonova, K., Pérez-Fernández, D., Gutiérrez-Hernando, J., Gutiérrez-Fandiño, A., Callejas, Z. y Griol, D. (2025). EsCorpiusBias: The contextual annotation and transformer-based detection of racism and sexism in Spanish dialogue. *Future Internet, 17*(8), Artículo 340. https://doi.org/10.3390/fi17080340
- Mohammadi, H., Giachanou, A. y Bagheri, A. (2024). A transparent pipeline for identifying sexism in social media: Combining explainability with model prediction. *Applied Sciences, 14*(19), Artículo 8620. https://doi.org/10.3390/app14198620
- Ríos-Albert, E., Cerdán-Torregrosa, A., Espinar-Ruiz, E., Jaskulska, S., Jankowiak, B., Del Piccolo, L., Donisi, V., Dal Maso, F., Avery, S., Sousa, M., Silva, E., Neves, S., Stifter, V., Wallner, M. y Vives-Cases, C. (2026). «Sexual harassment definitely involves a hierarchical transgression»: Key informants' discourses on sexual harassment in European universities. *PLOS ONE, 21*(8), Artículo e0355556. https://doi.org/10.1371/journal.pone.0355556
- Wijaya, I. D., Putrada, A. G. y Oktaria, D. (2022). Overcoming data imbalance problems in sexual harassment classification with SMOTE. *International Journal on Information and Communication Technology, 8*(1), 20–29. https://doi.org/10.21108/ijoict.v8i1.622
""")

nb = nbf.v4.new_notebook()
nb.cells = celdas
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
SALIDA.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, SALIDA)
print(f"Cuaderno escrito: {SALIDA} | celdas: {len(celdas)}")
