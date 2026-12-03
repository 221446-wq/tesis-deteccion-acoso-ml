"""Construye notebooks/02_experimentacion.ipynb.
Uso: python scripts/construir_notebook_exp.py SALIDA.ipynb [interpretaciones.json]"""
import json
import sys
from pathlib import Path

import nbformat as nbf

SALIDA = Path(sys.argv[1])
INTERP = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")) if len(sys.argv) > 2 else {}
celdas = []


def md(t):
    celdas.append(nbf.v4.new_markdown_cell(t.strip("\n")))


def code(t):
    celdas.append(nbf.v4.new_code_cell(t.strip("\n")))


def interp(clave):
    t = INTERP.get(clave, "*(Interpretación por completar tras ejecutar el cuaderno.)*")
    md("> **Interpretación.** " + t.replace("\n", "\n> "))


md(r"""
# Experimentación: BETO frente a clasificadores clásicos y líneas base

**Tesis:** *Modelo BETO con ajuste fino para la clasificación binaria de acoso sexual en relatos de estudiantes de la UNSAAC*
**Autora:** Pamela Diaz Misme · **Asesor:** Mgt. Raúl Huillca Huallparimachi

Este cuaderno presenta la **Fase 2 (diseño)** y la **Fase 3 (validación)** del capítulo III, es decir, las etapas de modelado y evaluación de CRISP-DM. Como en el cuaderno de limpieza, cada paso explica **qué se hizo**, **por qué**, el **resultado** y su **interpretación**.

> **Corpus simulado.** Los datos son un corpus **simulado** que reproduce la estructura del formulario de recolección (Anexo C) y los problemas esperados en los datos reales (duplicados, datos personales, faltas de ortografía, casos ambiguos y etiquetas contradictorias). Sirve para validar el procedimiento antes de la recolección real (400–600 relatos). Los resultados **no** miden la prevalencia del acoso en la UNSAAC ni el desempeño que tendrá el modelo con relatos reales.

| Sección | Contenido |
|---|---|
| 1 | Diseño experimental y partición de los datos |
| 2 | Líneas base fijadas antes del entrenamiento |
| 3 | Validación cruzada y selección de la configuración $m^{*}$ |
| 4 | Evaluación única en el conjunto de prueba |
| 5 | Contraste de hipótesis (HG, HE1, HE2, HE3) |
| 6 | Controles de atajos: longitud, frases plantilla y relatos ambiguos |
| 7 | Análisis de errores |
| 8 | Costo computacional |
| 9 | Síntesis y discusión |

**Cómo se reproduce.** El entrenamiento lo hacen los *scripts*; este cuaderno **lee sus resultados** y hace todo el análisis estadístico.

| *Script* | Qué hace | Tiempo aproximado |
|---|---|---|
| `scripts/03_particion.py` | Partición 80/20, pliegues, lista léxica y frases plantilla | < 1 min |
| `scripts/03b_prueba_sin_plantillas.py` | Variantes de la prueba sin frases plantilla (robustez) | 1 min |
| `scripts/04_modelos_clasicos.py` | Modelos TF-IDF y líneas base: validación cruzada y prueba | 2 min |
| `scripts/05_beto.py` | Ajuste fino de BETO: validación cruzada y prueba | 4 h en una RTX 3050 |
""")

md(r"""
## Relación con los antecedentes

El diseño experimental responde a problemas de evaluación detectados en los antecedentes del capítulo II:

| Decisión en este cuaderno | Antecedente que la motiva |
|---|---|
| BETO se compara con regresión logística, SVM lineal y Naïve Bayes sobre los **mismos** relatos y pliegues | La SVM y Naïve Bayes son frecuentes en la detección de ciberacoso (Hasan et al., 2023); la regresión logística fue el modelo de comparación de Mohammadi et al. (2024) y Kharitonova et al. (2025) |
| TF-IDF y SMOTE se ajustan **solo con el entrenamiento de cada pliegue** | Wijaya et al. (2022) ubican SMOTE antes de separar la prueba, lo que pudo inflar sus métricas; Kapoor y Narayanan (2023) describen esta fuga |
| El umbral de decisión de BETO queda fijo en 0,5 y la lista léxica y el umbral de longitud se fijan sin mirar la prueba | Imbaquinga y Lara (2025) ajustaron el umbral de decisión sin indicar con qué datos |
| Comparaciones pareadas con la prueba de McNemar, intervalos *bootstrap* y una **línea base léxica** | Kharitonova et al. (2025): BETO obtuvo el mayor F1, pero McNemar no encontró diferencias significativas, y los modelos dependían mucho de las palabras explícitas |
| El macro F1 es la métrica principal | Las métricas de Mohammadi et al. (2024) parecen ponderadas por clase y no son comparables con un macro F1 |
""")

md("## 0. Configuración")
code(r"""
import json, os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, average_precision_score
from sklearn.feature_extraction.text import TfidfVectorizer
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore", category=FutureWarning)

RAIZ = Path.cwd() if (Path.cwd() / "corpus").exists() else Path.cwd().parent
sys.path.insert(0, str(RAIZ / "scripts"))
from comun_experimentos import metricas, cargar, linea_lexica, PART, RES, SEMILLA

# Cálculos por bloques repartidos entre hilos (NumPy y SciPy liberan el GIL): mismos
# resultados que el bucle de uno en uno, en menos tiempo y sin copiar las matrices.
from concurrent.futures import ThreadPoolExecutor
HILOS = min(8, os.cpu_count() or 1)
def en_hilos(funcion, elementos):
    with ThreadPoolExecutor(HILOS) as ex:
        return list(ex.map(funcion, elementos))

FIG = RAIZ / "resultados" / "03_experimentos" / "figuras"; FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.titleweight": "bold", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
from figuras_tesis import exportar_tesis

def guardar(n, tesis=None, ancho=1.0, alto=None):
    # PNG a 300 ppp para el cuaderno; si la figura va en la tesis, además una versión
    # en PDF vectorial dibujada a su tamaño en la página (resultados/.../figuras/tesis/)
    plt.savefig(FIG / f"{n}.png")
    if tesis:
        exportar_tesis(plt.gcf(), FIG / "tesis" / f"{tesis}.pdf", ancho, alto)
miles = lambda n: f"{n:,.0f}".replace(",", " ")

rp = json.loads((PART / "particion_resumen.json").read_text(encoding="utf-8"))
ent = json.loads((RES / "beto" / "entorno.json").read_text(encoding="utf-8"))
print("GPU:", ent["gpu"], "| PyTorch", ent["torch"], "| FP16:", ent["fp16"], "| modelo:", ent["modelo"])
""")

# --------------------------------------------------------------------------- 1
md("## 1. Diseño experimental y partición")
md(r"""
**Qué se hizo.**

1. **Partición.** El corpus final (571 217 relatos) se dividió en **desarrollo (80 %)** y **prueba (20 %)**, estratificando por clase y con semilla 42. Cada relato es de un participante distinto y los casi duplicados se eliminaron en la limpieza, así que dividir por relato equivale a dividir **por participante**, como exige la tesis.
2. **Datos de modelado.** Del desarrollo se tomó una muestra estratificada de **50 000 relatos**, **la misma para todos los modelos**, repartida en 5 pliegues estratificados.
3. **Configuraciones evaluadas**, según la variable independiente de la tesis:

| Grupo | Configuración | Tratamiento del desbalance |
|---|---|---|
| Propuesto | BETO (`bert-base-spanish-wwm-cased`) con ajuste fino | sin tratamiento · ponderación de clases |
| Comparación | Regresión logística (RL), SVM lineal y Naïve Bayes (NB) con TF-IDF de unigramas y bigramas | sin tratamiento · ponderación · SMOTE |
| Líneas base | Mayoritaria (siempre 0) · Léxica (palabras clave) · **Longitud** («más de *k* palabras → acoso») | — |

Son las 13 configuraciones de la tesis más la **línea base de longitud**, que se agrega porque el análisis exploratorio mostró que la longitud es un atajo.

**Por qué 50 000 relatos y no los 456 973 del desarrollo.** El ajuste fino de BETO con todo el desarrollo llevaría varios días en la GPU disponible (78 relatos por segundo). Con 50 000 relatos, cada entrenamiento dura unos 20 minutos y la validación cruzada completa es viable. Que **todos** los modelos usen los mismos 50 000 relatos garantiza la comparación «en igualdad de condiciones» que plantea la tesis. La prueba, en cambio, usa los **114 244 relatos completos**, para que los intervalos de confianza sean estrechos.
""")
code(r"""
part = pd.read_csv(PART / "particion.csv")
tabla = pd.DataFrame({
    "conjunto": ["Corpus final", "Desarrollo (80 %)", "· de ellos, modelado", "Prueba (20 %)"],
    "relatos": [rp["corpus"], rp["desarrollo"], rp["modelado"], rp["prueba"]],
    "% con acoso": [rp["pct_positivos"][k] for k in ("corpus", "desarrollo", "modelado", "prueba")]})
display(tabla)
print("Relatos por pliegue:", rp["relatos_por_pliegue"])
print("¿Algún relato en desarrollo y prueba a la vez?", bool(set(part.id_relato[part.conjunto == "desarrollo"]) & set(part.id_relato[part.conjunto == "prueba"])))
""")
md(r"""
**Control de fuga entre modelado y prueba.** Aunque ningún relato se repite, se comprueba que tampoco haya **casi duplicados** entre los 50 000 relatos de modelado y la prueba. Para 5 000 relatos de prueba al azar se calcula la similitud coseno (TF-IDF) con su relato más parecido del conjunto de modelado.
""")
code(r"""
mod_ids = pd.read_csv(PART / "modelado_pliegues.csv").id_relato
te_ids = part.loc[part.conjunto == "prueba", "id_relato"].sample(5000, random_state=SEMILLA)
d = cargar(pd.concat([mod_ids, te_ids]), ("id_relato", "texto_procesado"))
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(d.texto_procesado[d.id_relato.isin(mod_ids)])
Xm, Xt = vec.transform(d.texto_procesado[d.id_relato.isin(mod_ids)]), vec.transform(d.texto_procesado[d.id_relato.isin(te_ids)])
XmT = Xm.T.tocsr()
mejor = np.concatenate(en_hilos(lambda i: (Xt[i:i + 500] @ XmT).max(1).toarray().ravel(), range(0, Xt.shape[0], 500)))
print(f"Relatos de prueba con un casi duplicado (coseno ≥ 0,85) en el modelado: {100 * (mejor >= 0.85).mean():.2f} % "
      f"| similitud mediana con el más parecido: {np.median(mejor):.2f}")
fig, ax = plt.subplots(figsize=(8, 3))
ax.hist(mejor, bins=50, color="#4C72B0"); ax.axvline(0.85, color="#C44E52", ls="--", label="Umbral 0,85"); ax.legend()
ax.set_xlabel("Similitud con el relato de modelado más parecido"); ax.set_ylabel("Relatos de prueba")
ax.set_title("Control de fuga: prueba frente a modelado"); guardar("01_control_fuga"); plt.show()
""")
interp("particion")

# --------------------------------------------------------------------------- 2
md("## 2. Líneas base fijadas antes del entrenamiento")
md(r"""
**Qué se hizo.** Antes de entrenar cualquier modelo, y **solo con datos de desarrollo**, se fijó lo siguiente:

- **Línea base léxica:** marca como acoso todo relato que contenga al menos un término de una lista de términos sexuales explícitos, en forma lematizada. Es la Ecuación de la línea base léxica de la tesis.
- **Línea base de longitud:** «más de *k* palabras → acoso», con *k* elegido para maximizar el macro F1 **en el entrenamiento**, nunca en la prueba.
- **Frases plantilla:** las frases presentes en al menos el 1 % de los relatos de modelado y al menos 5 veces más frecuentes en una clase que en la otra. Se usan en la prueba de robustez (sección 6).

**Por qué.** Si la lista o el umbral se eligieran mirando la prueba, las líneas base quedarían favorecidas o perjudicadas artificialmente, y la comparación dejaría de ser justa.
""")
code(r"""
tiempos = json.loads((RES / "clasicos" / "tiempos_y_parametros.json").read_text())
print("Lista léxica:", ", ".join(rp["lista_lexica"]))
print(f"\nUmbral de longitud elegido en el modelado: más de {tiempos['umbral_longitud']} palabras → acoso")
print("\nFrases plantilla de la clase 0:"); print("\n".join("  · " + f for f in rp["frases_plantilla"]["clase_0"]))
print("Frases plantilla de la clase 1:"); print("\n".join("  · " + f for f in rp["frases_plantilla"]["clase_1"]))
""")

# --------------------------------------------------------------------------- 3
md("## 3. Validación cruzada y selección de $m^{*}$")
md(r"""
**Qué se hizo.** Se siguió el Algoritmo 1 de la tesis:

1. Cada configuración se entrenó 5 veces, cada vez con 4 pliegues (40 000 relatos), y se evaluó en el pliegue restante (10 000 relatos).
2. En los modelos clásicos, el TF-IDF y SMOTE se ajustan **solo con el entrenamiento de cada pliegue**, para que no haya fuga.
3. Para cada modelo clásico y tratamiento se probaron 3 valores del hiperparámetro de regularización (C o α) y se eligió el de mayor macro F1 medio.
4. BETO se entrenó con hiperparámetros fijos, los recomendados para BERT-base (tasa de aprendizaje 2·10⁻⁵, 2 épocas, lote efectivo 16, `max_length` 256), porque explorar una rejilla multiplicaría el tiempo de GPU.
5. **$m^{*}$** es la configuración de BETO con mayor macro F1 medio; si dos empatan, gana la de mayor F1 de la clase positiva.

**Por qué.** La validación cruzada permite elegir hiperparámetros y estimar la variabilidad **sin tocar la prueba**. Así, la prueba se usa una sola vez y da una estimación honesta del desempeño.
""")
code(r"""
cvc = pd.read_csv(RES / "clasicos" / "cv_resultados.csv")
mej = pd.read_csv(RES / "clasicos" / "mejores_hiperparametros.csv")
cvb = pd.read_csv(RES / "beto" / "cv_resultados.csv")

# Rejilla de hiperparámetros de los modelos clásicos (macro F1 medio)
rej = cvc[cvc.modelo.isin(["RL", "SVM", "NB"])].groupby(["modelo", "tratamiento", "valor"])["macro_f1"].mean().unstack()
display(rej.round(4))

sel = cvc.merge(mej[["modelo", "tratamiento", "valor"]], on=["modelo", "tratamiento", "valor"])
base = cvc[cvc.modelo.isin(["Mayoritaria", "Léxica", "Longitud"])]
cv_todo = pd.concat([
    cvb.assign(config="BETO_" + cvb.config),
    sel.assign(config=sel.modelo + "_" + sel.tratamiento),
    base.assign(config=base.modelo)])[["config", "pliegue", "precision", "exhaustividad", "f1_pos", "macro_f1"]]
res_cv = cv_todo.groupby("config").agg(macro_F1=("macro_f1", "mean"), de=("macro_f1", "std"),
                                       F1_pos=("f1_pos", "mean"), exhaustividad=("exhaustividad", "mean"),
                                       precision=("precision", "mean")).sort_values("macro_F1", ascending=False)
display(res_cv.round(4))
m_estrella = ent["m_estrella"]
print("m* (configuración de BETO seleccionada en validación cruzada):", m_estrella)
""")
code(r"""
orden = res_cv.index.tolist()
color = lambda c: "#C44E52" if c.startswith("BETO") else ("#8C8C8C" if c in ("Mayoritaria", "Léxica", "Longitud") else "#4C72B0")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})
np.random.seed(SEMILLA)  # el desplazamiento aleatorio (jitter) de los puntos queda fijo: figura reproducible
sns.stripplot(data=cv_todo, y="config", x="macro_f1", order=orden, ax=a1, palette={c: color(c) for c in orden}, size=6, hue="config", legend=False)
a1.errorbar(res_cv.macro_F1, range(len(orden)), xerr=res_cv.de, fmt="|", color="black", ms=14)
a1.set_xlabel("Macro F1 en cada pliegue"); a1.set_ylabel(""); a1.set_title("Todas las configuraciones (5 pliegues)")
zoom = cv_todo[~cv_todo.config.isin(["Mayoritaria", "Léxica", "Longitud"])]
oz = [c for c in orden if c in set(zoom.config)]
sns.stripplot(data=zoom, y="config", x="macro_f1", order=oz, ax=a2, palette={c: color(c) for c in oz}, size=6, hue="config", legend=False)
a2.set_xlabel("Macro F1"); a2.set_ylabel(""); a2.set_title("Modelos entrenados (eje ampliado)")
plt.tight_layout(); guardar("03_validacion_cruzada", "fig4_validacion_cruzada", 1.0, 4.2); plt.show()
""")
interp("cv")

# --------------------------------------------------------------------------- 4
md("## 4. Evaluación única en el conjunto de prueba")
md(r"""
**Qué se hizo.** Cada configuración, con su hiperparámetro elegido, se reentrenó con los 50 000 relatos de modelado y se evaluó **una sola vez** en los 114 244 relatos de prueba. Para cada métrica se calculó un **intervalo de confianza del 95 % por *bootstrap*** (1 000 remuestreos de la prueba, percentiles 2,5 y 97,5). Se usan **los mismos remuestreos para todos los modelos**, porque así las diferencias entre modelos también tienen su intervalo (comparación pareada).

**Por qué.** Un solo número no dice cuánto podría variar con otra muestra de relatos. El intervalo sí lo dice, y es el criterio de decisión que fija la Tabla de contraste de hipótesis de la tesis.
""")
code(r"""
pc = pd.read_csv(RES / "clasicos" / "predicciones_prueba.csv.gz")
ids_b = pd.read_csv(RES / "beto" / "ids_prueba.csv").id_relato
assert (ids_b.values == pc.id_relato.values).all(), "las predicciones no están alineadas"
y = pc.etiqueta.to_numpy()
PRED, PROB = {}, {}
for c in ("sin_tratamiento", "ponderacion"):
    z = np.load(RES / "beto" / f"predicciones_{c}.npz")
    PROB[f"BETO_{c}"] = z["prueba"]; PRED[f"BETO_{c}"] = (z["prueba"] >= 0.5).astype(int)
for col in pc.columns:
    if col.endswith("_pred"):
        nombre = col[:-5].replace("Lexica", "Léxica")
        PRED[nombre] = pc[col].to_numpy()
    elif col.endswith("_puntaje"):
        PROB[col[:-8]] = pc[col].to_numpy()

def bootstrap(y, pred, B=1000, semilla=SEMILLA):
    # Un hilo por configuración. Cada hilo genera las mismas B remuestras (misma semilla),
    # así que todas las configuraciones se evalúan sobre las mismas remuestras.
    n = len(y)
    def una_config(k):
        rng = np.random.default_rng(semilla); out = np.empty((B, 4))
        for b in range(B):
            i = rng.integers(0, n, n); yb = y[i]
            p = pred[k][i]; tp = np.sum((p == 1) & (yb == 1)); fp = np.sum((p == 1) & (yb == 0))
            fn = np.sum((p == 0) & (yb == 1)); tn = n - tp - fp - fn
            pr = tp / (tp + fp) if tp + fp else 0; re = tp / (tp + fn); f1 = 2 * pr * re / (pr + re) if pr + re else 0
            f0 = 2 * tn / (2 * tn + fn + fp); out[b] = (pr, re, f1, (f1 + f0) / 2)
        return out
    nombres = list(pred)
    return dict(zip(nombres, en_hilos(una_config, nombres)))

BOOT = bootstrap(y, PRED)
filas = []
for k, p in PRED.items():
    m = metricas(y, p); lo, hi = np.percentile(BOOT[k], [2.5, 97.5], axis=0)
    filas.append({"config": k, "precisión": m["precision"], "IC_P": f"[{lo[0]:.3f}, {hi[0]:.3f}]",
                  "exhaustividad": m["exhaustividad"], "IC_R": f"[{lo[1]:.3f}, {hi[1]:.3f}]",
                  "F1 (acoso)": m["f1_pos"], "macro F1": m["macro_f1"], "IC macro F1": f"[{lo[3]:.3f}, {hi[3]:.3f}]"})
res_te = pd.DataFrame(filas).set_index("config").sort_values("macro F1", ascending=False)
res_te.to_csv(RES / "resultados_prueba.csv")
res_te.round(4)
""")
code(r"""
fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, (j, nom) in zip(axs, [(3, "Macro F1"), (1, "Exhaustividad (clase acoso)")]):
    o = res_te.index.tolist()
    val = [ [metricas(y, PRED[k])[["precision","exhaustividad","f1_pos","macro_f1"][j]] for k in o] ][0]
    lo = [np.percentile(BOOT[k][:, j], 2.5) for k in o]; hi = [np.percentile(BOOT[k][:, j], 97.5) for k in o]
    ax.barh(o, val, xerr=[np.subtract(val, lo), np.subtract(hi, val)], color=[color(k) for k in o], capsize=2)
    ax.invert_yaxis(); ax.set_xlabel(nom + " (IC 95 %)"); ax.set_xlim(0, 1)
    for i, v in enumerate(val): ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
axs[0].set_title("Macro F1 en la prueba (114 244 relatos)"); axs[1].set_title("Exhaustividad en la prueba")
plt.tight_layout(); guardar("04_resultados_prueba", "fig4_resultados_prueba", 1.0, 4.2); plt.show()
""")
code(r"""
mejor_clasico = res_te.drop([k for k in res_te.index if k.startswith("BETO") or k in ("Mayoritaria", "Léxica", "Longitud")]).index[0]
fig, axs = plt.subplots(2, 2, figsize=(8, 6.4))
for ax, k in zip(axs.flat, [m_estrella, mejor_clasico, "Léxica", "Longitud"]):
    cm = confusion_matrix(y, PRED[k])
    sns.heatmap(cm, annot=[[f"{v:,}".replace(",", " ") for v in r] for r in cm], fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred. 0", "Pred. 1"], yticklabels=["Real 0", "Real 1"])
    ax.tick_params(axis="y", rotation=0); ax.set_title(k, fontsize=10)
plt.suptitle("Matrices de confusión en la prueba", fontweight="bold"); plt.tight_layout(); guardar("04b_matrices_confusion", "fig4_matrices_confusion", 0.75); plt.show()

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for k in [m_estrella, "BETO_ponderacion" if m_estrella != "BETO_ponderacion" else "BETO_sin_tratamiento", mejor_clasico]:
    pr, re, _ = precision_recall_curve(y, PROB[k]); ax.plot(re, pr, label=f"{k} (AP = {average_precision_score(y, PROB[k]):.3f})")
ax.set_xlabel("Exhaustividad"); ax.set_ylabel("Precisión"); ax.set_ylim(0.5, 1.01); ax.legend(fontsize=8, loc="lower left")
ax.set_title("Curvas precisión–exhaustividad"); guardar("04c_curvas_pr", "fig4_curvas_pr", 0.7); plt.show()
print("Mejor modelo clásico en la prueba:", mejor_clasico)
""")
interp("prueba")

# --------------------------------------------------------------------------- 5
md("## 5. Contraste de hipótesis")
md(r"""
**Criterios** (Tabla de contraste de hipótesis de la tesis, α = 0,05):

- **Comparaciones pareadas.** Todos los modelos se evalúan con los mismos relatos, así que se usa la **prueba de McNemar**. Esta prueba compara los casos en que un modelo acierta y el otro falla. Se aplica con corrección de continuidad, y en forma exacta si hay menos de 25 discordancias.
- **Diferencia de macro F1.** McNemar compara aciertos, no el macro F1. Por eso la diferencia de macro F1 se juzga con su **IC 95 % *bootstrap* pareado**: hay evidencia a favor si el límite inferior es mayor que 0.
- **Comparaciones múltiples.** Cuando se hacen varias comparaciones a la vez, los valores *p* se ajustan con el método de **Holm**.
""")
code(r"""
def mcnemar_p(a, b, y, mascara=None):
    m = np.ones(len(y), bool) if mascara is None else mascara
    ca, cb = (a == y)[m], (b == y)[m]
    t = [[np.sum(ca & cb), np.sum(ca & ~cb)], [np.sum(~ca & cb), np.sum(~ca & ~cb)]]
    exacta = (t[0][1] + t[1][0]) < 25
    return mcnemar(t, exact=exacta, correction=not exacta).pvalue, t[0][1], t[1][0]

def ic_dif(k1, k2, j):
    d = BOOT[k1][:, j] - BOOT[k2][:, j]; return np.percentile(d, [2.5, 97.5])

# Hipótesis general: m* frente a la línea base léxica, y m* frente a todas las demás (Holm)
filas = []
for k in PRED:
    if k == m_estrella: continue
    p, b, c = mcnemar_p(PRED[m_estrella], PRED[k], y)
    lo, hi = ic_dif(m_estrella, k, 3)
    filas.append({"comparación": f"{m_estrella} vs {k}", "Δ macro F1": metricas(y, PRED[m_estrella])["macro_f1"] - metricas(y, PRED[k])["macro_f1"],
                  "IC 95 % Δ": f"[{lo:+.4f}, {hi:+.4f}]", "IC_inf": lo, "IC_sup": hi, "IC>0": lo > 0, "m* acierta/otro falla": b, "m* falla/otro acierta": c, "p McNemar": p})
comp = pd.DataFrame(filas)
comp["p Holm"] = multipletests(comp["p McNemar"], method="holm")[1]
comp = comp.sort_values("Δ macro F1")
comp.to_csv(RES / "comparaciones_m_estrella.csv", index=False)   # lo usa el cuaderno 03 (discusión)
comp = comp.drop(columns=["IC_inf", "IC_sup"])
display(comp.style.format({"Δ macro F1": "{:+.4f}", "p McNemar": "{:.2e}", "p Holm": "{:.2e}"}))
hg = comp[comp["comparación"].str.endswith("vs Léxica")].iloc[0]
print(f"HIPÓTESIS GENERAL → Δ macro F1 (m* − léxica) = {hg['Δ macro F1']:+.4f}, IC 95 % {hg['IC 95 % Δ']}, "
      f"p Holm = {hg['p Holm']:.2e} → {'SE RECHAZA H0' if (hg['IC>0'] and hg['p Holm'] < 0.05) else 'no se rechaza H0'}")
""")
md(r"""
**HE1 (acuerdo entre anotadores, κ ≥ 0,61).** Para calcular el kappa de Cohen se necesitan las etiquetas de **dos anotadores independientes** antes de resolver los desacuerdos. El corpus disponible trae una **sola** etiqueta por relato, ya consolidada, así que HE1 **no puede contrastarse** con estos datos. Queda pendiente de la fase de anotación con relatos reales, en la que cada relato debe guardar `anotador_1`, `anotador_2` y `etiqueta_final`. Lo más cercano que se puede observar aquí es el ruido de etiquetado detectado en la limpieza: 11 329 relatos con copias etiquetadas de forma contradictoria.
""")
code(r"""
# HE2: exhaustividad de BETO con ponderación frente a sin tratamiento
r_pon, r_sin = metricas(y, PRED["BETO_ponderacion"])["exhaustividad"], metricas(y, PRED["BETO_sin_tratamiento"])["exhaustividad"]
lo, hi = ic_dif("BETO_ponderacion", "BETO_sin_tratamiento", 1)
p2, b2, c2 = mcnemar_p(PRED["BETO_ponderacion"], PRED["BETO_sin_tratamiento"], y, y == 1)
print(f"HE2 → exhaustividad BETO ponderación = {r_pon:.4f} | sin tratamiento = {r_sin:.4f} | Δ = {r_pon - r_sin:+.4f}, "
      f"IC 95 % [{lo:+.4f}, {hi:+.4f}] | McNemar en positivos p = {p2:.2e}")
print(f"     → {'SE ACEPTA HE2' if lo > 0 else 'NO se acepta HE2'} (criterio: límite inferior del IC > 0)")
he2 = {"Δ": r_pon - r_sin, "IC": (lo, hi), "p": p2}
""")
code(r"""
# HE3: exhaustividad de m* frente a la léxica, global y en relatos sin términos explícitos (Holm)
te_txt = cargar(pc.id_relato, ("id_relato", "texto", "texto_procesado", "n_palabras", "etiqueta"))
assert (te_txt.id_relato.values == pc.id_relato.values).all()
explicito = PRED["Léxica"] == 1                    # contiene algún término de la lista
filas = []
for nombre, mascara in (("Global (relatos con acoso)", y == 1), ("Relatos con acoso SIN términos explícitos", (y == 1) & ~explicito)):
    p, b, c = mcnemar_p(PRED[m_estrella], PRED["Léxica"], y, mascara)
    filas.append({"subconjunto": nombre, "n": int(mascara.sum()),
                  "exhaustividad m*": PRED[m_estrella][mascara].mean(), "exhaustividad léxica": PRED["Léxica"][mascara].mean(),
                  "m* detecta/léxica no": b, "léxica detecta/m* no": c, "p McNemar": p})
he3 = pd.DataFrame(filas); he3["p Holm"] = multipletests(he3["p McNemar"], method="holm")[1]
display(he3.style.format({"exhaustividad m*": "{:.4f}", "exhaustividad léxica": "{:.4f}", "p McNemar": "{:.2e}", "p Holm": "{:.2e}"}))
""")
code(r"""
resumen_h = pd.DataFrame([
    {"Hipótesis": "General", "Indicador": "Δ macro F1 (m* − léxica)", "Resultado": f"{hg['Δ macro F1']:+.4f}  IC {hg['IC 95 % Δ']}",
     "p (Holm)": f"{hg['p Holm']:.1e}", "Decisión": "Se rechaza H0" if (hg["IC>0"] and hg["p Holm"] < 0.05) else "No se rechaza H0"},
    {"Hipótesis": "HE1", "Indicador": "κ de Cohen entre anotadores", "Resultado": "No disponible (una sola etiqueta por relato)",
     "p (Holm)": "—", "Decisión": "No contrastable"},
    {"Hipótesis": "HE2", "Indicador": "Δ exhaustividad BETO (ponderación − sin)", "Resultado": f"{he2['Δ']:+.4f}  IC [{he2['IC'][0]:+.4f}, {he2['IC'][1]:+.4f}]",
     "p (Holm)": f"{he2['p']:.1e}", "Decisión": "Se acepta" if he2["IC"][0] > 0 else "No se acepta"},
    {"Hipótesis": "HE3", "Indicador": "Exhaustividad m* vs léxica (global / sin términos explícitos)",
     "Resultado": f"{he3['exhaustividad m*'][0]:.3f} vs {he3['exhaustividad léxica'][0]:.3f} / {he3['exhaustividad m*'][1]:.3f} vs {he3['exhaustividad léxica'][1]:.3f}",
     "p (Holm)": f"{he3['p Holm'].max():.1e}", "Decisión": "Se acepta" if (he3["p Holm"] < 0.05).all() and (he3["exhaustividad m*"] > he3["exhaustividad léxica"]).all() else "No se acepta"},
])
resumen_h.to_csv(RES / "contraste_hipotesis.csv", index=False)
resumen_h
""")
interp("hipotesis")

# --------------------------------------------------------------------------- 6
md("## 6. Controles de atajos")
md(r"""
El análisis exploratorio advirtió de **dos atajos**: la **longitud** del relato y las **frases plantilla** asociadas a una clase. Un desempeño alto no basta: hay que comprobar que el modelo **no dependa** de ellos. Se hacen tres controles:

1. **Por franjas de longitud.** Se calcula el desempeño dentro de grupos de relatos de longitud parecida, los quintiles de número de palabras. Dentro de cada franja la longitud casi no informa, así que la regla de longitud debería caer y un modelo que lee el contenido debería mantenerse.
2. **Sin frases plantilla.** Se quitan de los relatos de prueba las frases plantilla y se vuelve a predecir. Hay dos variantes: **(a)** sin las fórmulas de cierre de la clase 0, que no describen la situación; **(b)** sin las frases de ambas clases, una versión estricta en la que algunas frases de la clase 1 sí describen la conducta.
3. **Relatos ambiguos.** Se observa qué hace el modelo con 5 000 relatos que los anotadores no pudieron etiquetar.
""")
code(r"""
quint = pd.qcut(te_txt.n_palabras, 5)
modelos_ctrl = [m_estrella, mejor_clasico, "Léxica", "Longitud"]
fil = []
for q in quint.cat.categories:
    m = (quint == q).to_numpy()
    for k in modelos_ctrl:
        fil.append({"franja de palabras": str(q), "config": k, "macro F1": metricas(y[m], PRED[k][m])["macro_f1"],
                    "% acoso": 100 * y[m].mean(), "n": int(m.sum())})
lon = pd.DataFrame(fil)
display(lon.pivot(index="franja de palabras", columns="config", values="macro F1").round(3)
        .join(lon.groupby("franja de palabras")[["% acoso", "n"]].first().round(1)))
fig, ax = plt.subplots(figsize=(9, 4))
for k in modelos_ctrl:
    s = lon[lon.config == k]; ax.plot(s["franja de palabras"], s["macro F1"], marker="o", label=k, color={"Léxica": "#55A868", "Longitud": "#DD8452"}.get(k, color(k)), ls="--" if k in ("Léxica", "Longitud") else "-")
ax.set_ylabel("Macro F1"); ax.set_xlabel("Quintil de longitud (palabras)"); ax.set_ylim(0, 1.02)
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
ax.set_title("Desempeño dentro de franjas de longitud parecida"); guardar("06a_por_longitud", "fig4_por_longitud", 0.9); plt.show()
""")
code(r"""
pr = pd.read_csv(RES / "clasicos" / "predicciones_robustez.csv.gz")
ids_r = pd.read_csv(RES / "beto" / "ids_robustez.csv")
assert (ids_r.id_relato.values == pr.id_relato.values).all()
for c in ("sin_tratamiento", "ponderacion"):
    pr[f"BETO_{c}_pred"] = (np.load(RES / "beto" / f"predicciones_{c}.npz")["robustez"] >= 0.5).astype(int)
pos = pd.Series(np.arange(len(pc)), index=pc.id_relato)
fil = []
for k in PRED:
    if k == "Mayoritaria": continue
    col = ("Lexica" if k == "Léxica" else k) + "_pred"
    fila = {"config": k, "original": metricas(y, PRED[k])["macro_f1"]}
    for v in ("sin_plantillas_0", "sin_plantillas_todas"):
        sub = pr[pr.variante == v]; p = PRED[k].copy(); p[pos[sub.id_relato].values] = sub[col].values
        fila[v] = metricas(y, p)["macro_f1"]
    fil.append(fila)
rob = pd.DataFrame(fil).set_index("config"); rob["caída (a)"] = rob.sin_plantillas_0 - rob.original
rob["caída (b)"] = rob.sin_plantillas_todas - rob.original
rob = rob.sort_values("sin_plantillas_todas", ascending=False)
mod_res = json.loads((PART / "prueba_sin_plantillas_resumen.json").read_text())["modificados"]
print(f"Relatos de prueba modificados: (a) {miles(mod_res['sin_plantillas_0'])} · (b) {miles(mod_res['sin_plantillas_todas'])}")
display(rob.round(4))
fig, ax = plt.subplots(figsize=(10, 4.8))
rob[["original", "sin_plantillas_0", "sin_plantillas_todas"]].plot(kind="barh", ax=ax, color=["#8C8C8C", "#DD8452", "#C44E52"], width=0.8)
ax.invert_yaxis(); ax.set_xlabel("Macro F1 en la prueba"); ax.set_xlim(0, 1); ax.legend(["Original", "(a) sin plantillas de la clase 0", "(b) sin plantillas de ambas clases"], fontsize=8)
ax.set_title("Robustez: desempeño al quitar las frases plantilla"); guardar("06b_robustez_plantillas"); plt.show()
""")
code(r"""
amb_p = {c: np.load(RES / "beto" / f"predicciones_{c}.npz")["ambiguos"] for c in ("sin_tratamiento", "ponderacion")}
pa = amb_p[m_estrella.replace("BETO_", "")]
seg_amb = np.maximum(pa, 1 - pa); seg_te = np.maximum(PROB[m_estrella], 1 - PROB[m_estrella])
print(f"Relatos ambiguos clasificados como acoso por {m_estrella}: {100 * (pa >= 0.5).mean():.1f} %")
print(f"Confianza media (prob. de la clase elegida): ambiguos = {seg_amb.mean():.3f} | prueba = {seg_te.mean():.3f}")
print(f"Relatos con confianza < 0,8: ambiguos = {100 * (seg_amb < 0.8).mean():.1f} % | prueba = {100 * (seg_te < 0.8).mean():.1f} %")
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(PROB[m_estrella], bins=50, density=True, alpha=0.5, label="Prueba (etiquetados)", color="#4C72B0")
ax.hist(pa, bins=50, density=True, alpha=0.6, label="Ambiguos (sin etiqueta)", color="#DD8452")
ax.set_xlabel("Probabilidad de acoso según m*"); ax.set_ylabel("Densidad"); ax.set_yscale("log")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
ax.set_title("¿Qué hace el modelo con los relatos ambiguos?"); guardar("06c_ambiguos", "fig4_ambiguos", 0.85); plt.show()
amb_txt = pd.read_csv(RES / "beto" / "muestra_ambiguos.csv").assign(p=pa)
for _, r in pd.concat([amb_txt.nlargest(2, "p"), amb_txt.iloc[(amb_txt.p - 0.5).abs().argsort()[:2]], amb_txt.nsmallest(2, "p")]).iterrows():
    print(f"  p = {r.p:.3f} · {r.texto[:200]}")
""")
interp("atajos")

# --------------------------------------------------------------------------- 7
md("## 7. Análisis de errores")
md(r"""
**Qué se hizo.**

1. Se contaron los falsos negativos (acoso no detectado) y los falsos positivos de $m^{*}$.
2. Se midió cómo cambia la tasa de error según tres factores: si el relato tiene términos explícitos, su longitud y si contiene frases plantilla.
3. Se leyeron los errores en los que el modelo estaba **más seguro**.
4. Se comparó con el mejor modelo clásico: si ambos fallan en los mismos relatos, el problema suele estar **en la etiqueta o en la ambigüedad del relato**, no en el modelo.

**Por qué.** La tesis pide revisar los errores uno por uno para entender sus causas (negaciones, insinuaciones, falta de contexto, ironía). Saber **dónde** falla el modelo es tan importante como su promedio, sobre todo en una herramienta pensada para apoyar a personas.
""")
code(r"""
p = PRED[m_estrella]; prob = PROB[m_estrella]
fn, fp = (y == 1) & (p == 0), (y == 0) & (p == 1)
print(f"{m_estrella}: falsos negativos = {fn.sum()} ({100 * fn.sum() / (y == 1).sum():.2f} % de los relatos con acoso) | "
      f"falsos positivos = {fp.sum()} ({100 * fp.sum() / (y == 0).sum():.2f} % de los relatos sin acoso)")
pl0 = te_txt.texto.str.lower().apply(lambda t: any(f in t for f in rp["frases_plantilla"]["clase_0"]))
pl1 = te_txt.texto.str.lower().apply(lambda t: any(f in t for f in rp["frases_plantilla"]["clase_1"]))
fac = pd.DataFrame({"error": (p != y), "fn": fn, "fp": fp, "explícito": np.where(explicito, "con términos explícitos", "sin términos explícitos"),
                    "plantilla": np.select([pl0, pl1], ["plantilla clase 0", "plantilla clase 1"], "sin plantilla"),
                    "longitud": pd.qcut(te_txt.n_palabras, 5).astype(str), "y": y})
for f in ("explícito", "plantilla", "longitud"):
    t = fac.groupby(f).agg(relatos=("error", "size"), tasa_error=("error", "mean"),
                           pct_FN_en_acoso=("fn", lambda s: s[fac.loc[s.index, "y"] == 1].mean()),
                           pct_FP_en_no_acoso=("fp", lambda s: s[fac.loc[s.index, "y"] == 0].mean()))
    display((t * [1, 100, 100, 100]).round(2).rename(columns={"tasa_error": "% error", "pct_FN_en_acoso": "% FN (de acoso)", "pct_FP_en_no_acoso": "% FP (de no acoso)"}))
""")
code(r"""
pcm = PRED[mejor_clasico]
ambos = ((p != y) & (pcm != y)).sum(); solo_b = ((p != y) & (pcm == y)).sum(); solo_c = ((p == y) & (pcm != y)).sum()
print(f"Errores: ambos fallan = {ambos} | solo {m_estrella} = {solo_b} | solo {mejor_clasico} = {solo_c}")
print(f"→ el {100 * ambos / max(1, (p != y).sum()):.0f} % de los errores de {m_estrella} también los comete {mejor_clasico}")

def mostrar(mascara, titulo, n=6, mas_seguro=True):
    idx = np.flatnonzero(mascara); orden = np.argsort(np.abs(prob[idx] - 0.5))[::-1 if mas_seguro else 1][:n]
    print(f"\n=== {titulo}")
    for i in idx[orden]:
        print(f"  [real {y[i]} · p(acoso) = {prob[i]:.3f}] {te_txt.texto[i][:260]}")
mostrar(fn, "Falsos negativos más seguros (acoso que el modelo no ve)")
mostrar(fp, "Falsos positivos más seguros (el modelo ve acoso donde la etiqueta dice que no)")
mostrar(fn & ~explicito, "Falsos negativos sin términos explícitos", n=4)
""")
interp("errores")

# --------------------------------------------------------------------------- 8
md("## 8. Costo computacional")
code(r"""
filas = []
for c in ("sin_tratamiento", "ponderacion"):
    z = np.load(RES / "beto" / f"predicciones_{c}.npz")
    filas.append({"config": f"BETO_{c}", "entrenamiento (s)": float(z["segundos_entrenamiento"]),
                  "predicción de 114 244 relatos (s)": float(z["segundos_prediccion_prueba"]), "hardware": ent["gpu"]})
for k, v in tiempos.items():
    if isinstance(v, dict):
        filas.append({"config": k, "entrenamiento (s)": v["entrenamiento_s"] + tiempos["vectorizacion_s"],
                      "predicción de 114 244 relatos (s)": v["prediccion_prueba_s"], "hardware": "CPU"})
costo = pd.DataFrame(filas).set_index("config")
costo["relatos/s en predicción"] = 114244 / costo["predicción de 114 244 relatos (s)"]
costo.round(1)
""")
interp("costo")

# --------------------------------------------------------------------------- 9
md("## 9. Síntesis y discusión")
interp("sintesis")
md(r"""
### Contraste con los antecedentes

- **BETO frente a los modelos clásicos.** El empate coincide con Kharitonova et al. (2025), que en diálogos en español encontraron que BETO tenía el mayor F1, pero sin diferencias significativas según McNemar. Las causas probables son distintas: ellos lo atribuyen al tamaño moderado de sus datos; aquí la prueba es grande, y el empate se explica por el techo común que imponen las etiquetas inconsistentes (sección 7).
- **Las cifras no se comparan directamente con las de otros estudios.** El AUC de 0,95 de Wijaya et al. (2022), el F1 macro de 96,16 % de Imbaquinga y Lara (2025) y el F1 de 0,76 de Mohammadi et al. (2024) corresponden a otras tareas (tipos de acoso, grooming por autor del mensaje, sexismo) y a otras formas de evaluar. Además, este corpus es **simulado**.
- **Lo que sí se comparte** es el procedimiento: eliminar las copias antes de dividir, ajustar todo solo con el entrenamiento y contrastar las diferencias con pruebas pareadas. Ese procedimiento es el que se repetirá con los relatos reales.
""")
md(r"""
---
**Archivos generados:**

- `resultados/03_experimentos/resultados_prueba.csv` y `contraste_hipotesis.csv`;
- las figuras, en `resultados/03_experimentos/figuras/`;
- los modelos BETO entrenados, en `modelos/beto_*` (para el prototipo).

**Referencias citadas en el cuaderno**
- Hasan, M. T., Hossain, M. A. E., Mukta, M. S. H., Akter, A., Ahmed, M. y Islam, S. (2023). A review on deep-learning-based cyberbullying detection. *Future Internet, 15*(5), Artículo 179. https://doi.org/10.3390/fi15050179
- Imbaquinga Guaña, J. R. y Lara Anago, N. A. (2025). *Modelo para la detección y prevención de cibergrooming y cibersexting utilizando algoritmos de procesamiento de lenguaje natural y técnicas de clasificación en aprendizaje automático* [Tesis de grado, Universidad de las Fuerzas Armadas ESPE]. https://repositorio.espe.edu.ec/handle/21000/61636
- Kapoor, S. y Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), Artículo 100804. https://doi.org/10.1016/j.patter.2023.100804
- Kharitonova, K., Pérez-Fernández, D., Gutiérrez-Hernando, J., Gutiérrez-Fandiño, A., Callejas, Z. y Griol, D. (2025). EsCorpiusBias: The contextual annotation and transformer-based detection of racism and sexism in Spanish dialogue. *Future Internet, 17*(8), Artículo 340. https://doi.org/10.3390/fi17080340
- Mohammadi, H., Giachanou, A. y Bagheri, A. (2024). A transparent pipeline for identifying sexism in social media: Combining explainability with model prediction. *Applied Sciences, 14*(19), Artículo 8620. https://doi.org/10.3390/app14198620
- Wijaya, I. D., Putrada, A. G. y Oktaria, D. (2022). Overcoming data imbalance problems in sexual harassment classification with SMOTE. *International Journal on Information and Communication Technology, 8*(1), 20–29. https://doi.org/10.21108/ijoict.v8i1.622
""")

nb = nbf.v4.new_notebook(); nb.cells = celdas
nb.metadata["kernelspec"] = {"display_name": "Python 3 (tesis)", "language": "python", "name": "python3"}
SALIDA.parent.mkdir(parents=True, exist_ok=True); nbf.write(nb, SALIDA)
print("Cuaderno escrito:", SALIDA, "| celdas:", len(celdas))
