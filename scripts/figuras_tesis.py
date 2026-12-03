"""Versión de cada figura para la tesis (PDF vectorial).

Las figuras de los cuadernos se dibujan grandes para verlas en pantalla. Si se insertan
tal cual en la tesis, LaTeX las reduce a la mitad y el texto queda en unos 5 pt. Esta
función hace una copia de la figura y la prepara para la página:

* la redibuja al ancho que ocupa en la tesis (ancho de texto = 16,5 cm), con letra de 8 a 10 pt;
* usa los mismos nombres que las tablas («SVM con ponderación» en vez de «SVM_ponderacion»);
* escribe los decimales con coma, como el resto del documento;
* quita el título interno (en la tesis lo da el pie de figura) y rotula los paneles a), b)…;
* la guarda en PDF vectorial, que se ve nítido a cualquier ampliación.

La figura original del cuaderno no se modifica.
"""
import math
import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.category import StrCategoryFormatter
from matplotlib.text import Text

ANCHO_TEXTO = 469.755 / 72.27    # pulgadas: \textwidth de la tesis (carta, márgenes de 2,54 cm)
LETRA_MIN, LETRA_MAX = 8.0, 10.0  # tamaño de letra impreso (pt)

_MODELOS = {"RL": "RL", "SVM": "SVM", "NB": "NB", "BETO": "BETO"}
_TRAT = {"sin_tratamiento": "sin tratamiento", "ponderacion": "con ponderación", "smote": "con SMOTE"}
_BASES = {"Mayoritaria": "Línea base mayoritaria", "Léxica": "Línea base léxica", "Longitud": "Línea base de longitud"}


def renombrar(s: str) -> str:
    """Nombres de la tesis y coma decimal."""
    if not s:
        return s
    s = re.sub(r"\b(RL|SVM|NB|BETO)_(sin_tratamiento|ponderacion|smote)\b",
               lambda m: f"{_MODELOS[m.group(1)]} {_TRAT[m.group(2)]}", s)
    if s.strip() in _BASES:
        s = _BASES[s.strip()]
    # intervalos de pandas.qcut, p. ej. «(24.999, 38.0]» → «25–38»
    s = re.sub(r"\((-?\d+(?:\.\d+)?), (-?\d+(?:\.\d+)?)\]",
               lambda m: f"{math.floor(float(m.group(1))) + 1}–{math.floor(float(m.group(2)))}", s)
    s = re.sub(r"(?<=\d)\.(?=\d)", ",", s)          # 0.967 → 0,967
    s = s.replace("IC 95 %", "IC 95 %")
    return s


class _Coma(ticker.ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def _letra(s: float) -> float:
    return min(LETRA_MAX, max(LETRA_MIN, 0.85 * s))


def exportar_tesis(fig, ruta, ancho=1.0, alto=None, paneles=True):
    """Guarda en `ruta` (PDF) la versión de `fig` para la tesis.

    ancho: fracción del ancho de texto que ocupa en LaTeX (la misma de \\includegraphics).
    alto:  alto en pulgadas; por omisión conserva la proporción de la figura original.
    """
    f = pickle.loads(pickle.dumps(fig))
    w, h = f.get_size_inches()
    W = ANCHO_TEXTO * ancho
    f.set_size_inches(W, alto if alto else h * W / w)

    if f._suptitle is not None:
        f._suptitle.set_text("")
    ejes = [a for a in f.axes if a.get_label() != "<colorbar>"]
    con_titulo = [a for a in ejes if a.get_title()]
    for i, a in enumerate(con_titulo):
        t = renombrar(a.get_title())
        a.set_title("")                                   # título centrado original
        if paneles and len(ejes) > 1:
            a.set_title(f"{'abcdefgh'[i]}) {t}", fontsize=LETRA_MAX, fontweight="normal", loc="left")

    for a in f.axes:
        for eje in (a.xaxis, a.yaxis):
            fmt = eje.get_major_formatter()
            if type(fmt) is ticker.ScalarFormatter:
                nuevo = _Coma(useOffset=False)
                eje.set_major_formatter(nuevo)
            elif isinstance(fmt, StrCategoryFormatter):
                fmt._units = {renombrar(k): v for k, v in fmt._units.items()}
            elif isinstance(fmt, ticker.FixedFormatter):
                fmt.seq = [renombrar(s) for s in fmt.seq]
            etiquetas = eje.get_ticklabels()
            if etiquetas:
                eje.set_tick_params(labelsize=_letra(etiquetas[0].get_fontsize()))
        a.set_xlabel(renombrar(a.get_xlabel())); a.set_ylabel(renombrar(a.get_ylabel()))

    saltar = {id(a.title) for a in f.axes} | {id(a._left_title) for a in f.axes}
    for a in f.axes:                       # las marcas de los ejes ya se ajustaron arriba
        for eje in (a.xaxis, a.yaxis):
            for tk in eje.get_major_ticks() + eje.get_minor_ticks():
                saltar |= {id(tk.label1), id(tk.label2)}
    for t in f.findobj(Text):
        if id(t) in saltar:
            continue
        t.set_fontsize(_letra(t.get_fontsize()))
        t.set_text(renombrar(t.get_text()))

    try:
        f.tight_layout()
    except Exception:
        pass
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    f.savefig(ruta, bbox_inches="tight", pad_inches=0.02)
    plt.close(f)
