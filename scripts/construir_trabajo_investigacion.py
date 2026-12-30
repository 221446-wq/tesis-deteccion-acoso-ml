"""Arma la versión «Trabajo de Investigación» (bachillerato) a partir de la tesis.

Lee las partes de la tesis en «Plan Tesis/partes/» y escribe en «Plan Tesis/partes_ti/»
una copia reorganizada según los Anexos 2 y 3 de la Directiva de Convalidación de la
FIEEIM-UNSAAC (Res. CU-323-2024-UNSAAC):

  Capítulo I   Introducción: generalidades, planteamiento y formulación del problema,
               justificación, alcances y limitaciones, objetivos, hipótesis y antecedentes.
  Capítulo II  Marco teórico.
  Capítulo III Metodología de la investigación.
  Capítulo IV  Resultados y discusión.

La tesis original no se modifica. Después de cambiar la tesis basta con volver a correr:
    python3 scripts/construir_trabajo_investigacion.py
y compilar «Plan Tesis/221446_Diaz_Misme_Pamela_Trabajo_Investigacion.tex».
"""
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent / "Plan Tesis"
SRC, DST = RAIZ / "partes", RAIZ / "partes_ti"
DST.mkdir(exist_ok=True)


def leer(nombre):
    return (SRC / f"{nombre}.tex").read_text(encoding="utf-8")


def cortar(texto, inicio, fin=None):
    """Devuelve el texto desde la línea que empieza con `inicio` hasta antes de la que empieza con `fin`."""
    lineas = texto.split("\n")
    i = next(k for k, l in enumerate(lineas) if l.startswith(inicio))
    j = len(lineas) if fin is None else next(k for k, l in enumerate(lineas) if k > i and l.startswith(fin))
    return "\n".join(lineas[i:j]).rstrip() + "\n"


def cambiar(texto, viejo, nuevo, veces=1):
    n = texto.count(viejo)
    if n != veces:
        raise SystemExit(f"Se esperaban {veces} apariciones y hay {n}: {viejo[:70]!r}")
    return texto.replace(viejo, nuevo)


def subir_nivel(texto):
    """\\subsection -> \\section (para pasar subsecciones a secciones)."""
    return re.sub(r"\\subsection\{", r"\\section{", texto)


def trabajo(texto):
    """La tesis se llama a sí misma «esta tesis»; en esta versión es «este trabajo»."""
    texto = re.sub(r"\b([Ee])sta tesis\b", lambda m: ("E" if m.group(1) == "E" else "e") + "ste trabajo", texto)
    return texto.replace("Uso en la tesis", "Uso en el trabajo")


def escribir(nombre, texto):
    (DST / f"{nombre}.tex").write_text(trabajo(texto), encoding="utf-8")


cap1, cap2, cap3 = leer("05capitulo1"), leer("06capitulo2"), leer("07capitulo3")
cap4, cap5 = leer("07a_capitulo4"), leer("07b_capitulo5")

# ------------------------------------------------------------------ Capítulo I
generalidades = r"""\section{Generalidades}
Este trabajo de investigación se desarrolló en la Escuela Profesional de Ingeniería Informática y de Sistemas de la \acrshort{unsaac} y se ubica en el procesamiento del lenguaje natural aplicado a un problema social: el acoso sexual en la universidad. Propone un modelo \acrshort{beto} con \glslink{ajustefino}{ajuste fino} que clasifica relatos escritos por estudiantes según describan o no una situación de acoso sexual, para apoyar, y no reemplazar, la revisión que realiza el personal de la universidad.

El procedimiento completo se desarrolló y validó con un \glslink{corpus}{corpus} simulado que reproduce la forma del formulario de recolección; la recolección de relatos reales, su doble anotación y el prototipo quedan para la siguiente etapa. Este capítulo presenta el planteamiento y la formulación del problema, la justificación, los alcances y las limitaciones, los objetivos, las hipótesis y los antecedentes.
"""

planteamiento = cortar(cap1, r"\section{Planteamiento del Problema}", r"\section{Justificación}")
planteamiento = cambiar(planteamiento, r"\section{Planteamiento del Problema}", r"\section{Planteamiento y Formulación del Problema}")
planteamiento = cambiar(planteamiento, "\\section{Formulación del Problema}\n", "")

justificacion = cortar(cap1, r"\section{Justificación}", r"\section{Objetivos}")
objetivos = cortar(cap1, r"\section{Objetivos}", r"\section{Delimitación del Estudio}")
objetivos = cambiar(objetivos, r"(Capítulo~III, Tabla~\ref{tab:hipotesis})", r"(Tabla~\ref{tab:hipotesis})")

alcances = cortar(cap1, r"\section{Delimitación del Estudio}", r"\section{Metodología}")
alcances = cambiar(alcances, r"\section{Delimitación del Estudio}", r"\section{Alcances y Limitaciones}")
alcances += r"""
\subsection{Limitaciones}
Como el procedimiento se validó con un \glslink{corpus}{corpus} simulado, sus métricas describen la simulación y no anticipan el desempeño con relatos reales. Por la misma razón, la primera hipótesis específica no pudo contrastarse, porque requiere la doble anotación independiente de los relatos reales, y \acrshort{beto} se ajustó con una submuestra de 50\,000 relatos. Estas limitaciones se detallan en la Sección~\ref{sec:ti_limitaciones}.
"""

hipotesis = cortar(cap3, r"\subsection{Hipótesis}", r"\subsection{Variables}")
hipotesis = cambiar(hipotesis, r"\subsection{Hipótesis}", r"\section{Hipótesis}")

antecedentes = cortar(cap2, r"\section{Antecedentes}", r"\section{Bases Teóricas}")
antecedentes = cambiar(antecedentes, r"\section{Antecedentes}", "\\section{Antecedentes (Estado del Arte)}\\label{sec:ti_antecedentes}")
# la tabla apaisada va antes de la sección: se conserva el comentario que la precede
escribir("05capitulo1", "\n".join([
    "% CAPÍTULO I: INTRODUCCIÓN (Anexo 3 de la Directiva de Convalidación)",
    r"\chapter{Introducción}", "", generalidades, planteamiento, justificacion,
    alcances, objetivos, hipotesis, antecedentes]))

# ------------------------------------------------------------------ Capítulo II
marco = cortar(cap2, r"\section{Bases Teóricas}")
escribir("06capitulo2", "% CAPÍTULO II: MARCO TEÓRICO\n\\chapter{Marco Teórico}\n\n" + marco)

# ------------------------------------------------------------------ Capítulo III
metodo = cortar(cap1, r"\section{Metodología}", r"\section{Presupuesto}")
metodo = cambiar(metodo, "\\section{Metodología}\nEsta sección describe la metodología completa.",
                 "Este capítulo describe la metodología completa.")
metodo = subir_nivel(metodo)
# orden: tipo ... técnicas de procesamiento | variables y propuesta | entorno, ética
antes_entorno = cortar(metodo, "Este capítulo describe", r"\section{Entorno de pruebas}")
entorno_etica = cortar(metodo, r"\section{Entorno de pruebas}")
variables = subir_nivel(cortar(cap3, r"\subsection{Variables}", r"\section{Metodología de Desarrollo}"))
propuesta = cortar(cap3, r"\section{Metodología de Desarrollo}")
presupuesto = cortar(cap1, r"\section{Presupuesto}")
escribir("07capitulo3", "\n".join([
    "% CAPÍTULO III: METODOLOGÍA DE LA INVESTIGACIÓN",
    r"\chapter{Metodología de la Investigación}", "",
    antes_entorno, variables, propuesta, entorno_etica, presupuesto]))

# ------------------------------------------------------------------ Capítulo IV
exp = cortar(cap4, r"\chapter{Experimentación}")
exp = cambiar(exp, r"\chapter{Experimentación}", r"\chapter{Resultados y Discusión}")
exp = cambiar(exp, "En este capítulo se describe el desarrollo experimental de la propuesta",
              "En este capítulo se presentan los resultados del desarrollo experimental de la propuesta, y su discusión,")
exp = cambiar(exp, "las consideraciones éticas del Capítulo I.", "las consideraciones éticas del Capítulo~III.")
exp = cambiar(exp, r"\subsection{Análisis de errores}", "\\subsection{Análisis de errores}\\label{sec:ti_errores}")

disc = cortar(cap5, r"\chapter{Resultados y Discusión}")
disc = cambiar(disc, "\\chapter{Resultados y Discusión}\n", "")
disc = cambiar(disc, "En este capítulo se reúnen los resultados del Capítulo~IV en el orden de los objetivos y las hipótesis, y se discuten frente a los antecedentes del Capítulo~II.",
               "A continuación se reúnen estos resultados en el orden de los objetivos y las hipótesis, y se discuten frente a los antecedentes (Sección~\\ref{sec:ti_antecedentes}).")
disc = cambiar(disc, "con los resultados del Capítulo~IV.", "con los resultados de este capítulo.")
disc = cambiar(disc, "y del Capítulo~IV.", "y de este capítulo.")
disc = cambiar(disc, r"(Capítulo~IV)", r"(Sección~\ref{sec:ti_errores})")
disc = cambiar(disc, r"\section{Limitaciones}", "\\section{Limitaciones}\\label{sec:ti_limitaciones}")
escribir("07a_capitulo4", "% CAPÍTULO IV: RESULTADOS Y DISCUSIÓN\n" + exp + "\n" + disc)

# ------------------------------------------------------------------ Introducción
intro = leer("04introduccion")
intro = re.sub(r"El documento se organiza en cinco capítulos\..*",
    lambda _: (r"El documento se organiza en cuatro capítulos. El Capítulo I presenta las generalidades, el planteamiento y la formulación del problema, la justificación, los alcances y las limitaciones, los objetivos, las hipótesis y los antecedentes. "
               r"El Capítulo II reúne el marco teórico: las bases teóricas de los modelos y las métricas, y las tecnologías usadas. "
               r"El Capítulo III describe la metodología de la investigación: el tipo, el diseño, las variables y la propuesta en tres fases: caracterización, diseño e implementación, y validación. "
               r"El Capítulo IV presenta los resultados de la experimentación con el \glslink{corpus}{corpus} simulado y su discusión frente a los antecedentes, los aportes y las limitaciones. "
               r"Al final se incluyen las conclusiones, las recomendaciones, las referencias bibliográficas y los anexos."), intro, count=1)
if "cuatro capítulos" not in intro:
    raise SystemExit("No se encontró el párrafo del mapa de capítulos en la introducción.")
escribir("04introduccion", intro)

# ------------------------------------------------------------------ Referencias
bib = leer("09bibliografia").replace("Bibliografía", "Referencias Bibliográficas")
escribir("09bibliografia", bib)

# ------------------------------------------------------------------ Carátula (Anexo 2)
escribir("01caratula", r"""% Carátula según el Anexo 2 de la Directiva de Convalidación (FIEEIM-UNSAAC)
\definecolor{caratulaRojo}{RGB}{204,28,28}
\definecolor{caratulaAzul}{RGB}{30,80,170}
\definecolor{caratulaVerde}{RGB}{20,124,44}
\newgeometry{top=2.5cm,bottom=2.5cm,left=2.7cm,right=2.7cm}
\begin{titlepage}
\singlespacing
\centering
\fontfamily{ptm}\selectfont
\hyphenpenalty=10000 \exhyphenpenalty=10000
{\fontsize{14}{20}\selectfont\bfseries UNIVERSIDAD NACIONAL DE SAN ANTONIO ABAD DEL CUSCO\par}
\vspace{6pt}
{\fontsize{14}{20}\selectfont\bfseries FACULTAD DE INGENIERÍA ELÉCTRICA, ELECTRÓNICA, INFORMÁTICA Y MECÁNICA\par}
\vspace{6pt}
{\fontsize{14}{20}\selectfont\bfseries ESCUELA PROFESIONAL DE INGENIERÍA INFORMÁTICA Y DE SISTEMAS\par}
\vspace{14pt}
\includegraphics[height=5cm]{imagenes/logo.png}\par
\vspace{14pt}
{\fontsize{14}{18}\selectfont\bfseries TRABAJO DE INVESTIGACIÓN\par}
\vspace{16pt}
{\fontsize{14}{20}\selectfont\bfseries
\textcolor{caratulaRojo}{MODELO BETO CON AJUSTE FINO}
\textcolor{caratulaAzul}{PARA LA CLASIFICACIÓN BINARIA DE ACOSO SEXUAL}
\textcolor{caratulaVerde}{EN RELATOS DE ESTUDIANTES DE LA UNSAAC}\par}
\vspace{20pt}
{\fontsize{12}{16}\selectfont\bfseries ELABORADO POR\par}
\vspace{4pt}
{\fontsize{12}{16}\selectfont \MakeUppercase{\tesista}\par}
\vspace{12pt}
{\fontsize{12}{16}\selectfont\bfseries ASESOR\par}
\vspace{4pt}
{\fontsize{12}{16}\selectfont \MakeUppercase{\asesor}\par}
\vspace{18pt}
{\fontsize{12}{16}\selectfont\bfseries Para optar al Grado Académico de Bachiller en Ingeniería Informática y de Sistemas\par}
\vspace{40pt}
\rule{7cm}{0.4pt}\par
\vspace{2pt}
{\fontsize{12}{16}\selectfont\bfseries DIRECTOR DE ESCUELA PROFESIONAL\par}
\vfill
{\fontsize{12}{16}\selectfont\bfseries CUSCO - PERÚ\par}
\vspace{6pt}
{\fontsize{12}{16}\selectfont\bfseries \anio\par}
\end{titlepage}
\restoregeometry
""")
print("Partes del Trabajo de Investigación escritas en", DST)
