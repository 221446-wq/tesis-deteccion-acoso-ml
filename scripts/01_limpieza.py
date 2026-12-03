#!/usr/bin/env python3
"""
01_limpieza.py — Fase 1: perfilado y limpieza del corpus de relatos.

Sigue la guía del asesor para DATOS DE TEXTO (Seminario de Investigación II):
  perfilado inicial -> duplicados -> nulos -> valores inválidos -> atípicos (solo
  detección) -> normalización (minúsculas, tildes, signos, emojis, stopwords,
  lematización) -> documentación de cada decisión.

Requisitos: la biblioteca estándar de Python (3.10 o superior) y `simplemma` para
lematizar. Es compatible con el entorno de referencia del profesor (Ubuntu 24.04,
Python 3.12). Si `simplemma` no se puede cargar (por ejemplo, en un Python compilado
sin el módulo `lzma`), el script se detiene: sin lematizar, el texto procesado no
sería el de la tesis.
El archivo se procesa por bloques de filas, así que no carga todo el corpus en memoria.
El trabajo por relato se reparte entre los núcleos de la CPU (--procesos).

Uso:
    python3 scripts/01_limpieza.py \
        --entrada corpus/formulario_etiquetado.csv \
        --salida-datos corpus/limpio \
        --salida-resultados resultados/01_limpieza
"""
from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import itertools
import json
import multiprocessing
import os
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path

try:  # lematizador (pip install simplemma)
    import simplemma  # type: ignore
    _ERROR_SIMPLEMMA = ""
except ImportError as e:  # pragma: no cover
    simplemma = None
    _ERROR_SIMPLEMMA = str(e)

csv.field_size_limit(sys.maxsize)

# ---------------------------------------------------------------------------
# Columnas del formulario
# ---------------------------------------------------------------------------
COL_FECHA = "Marca temporal"
COL_CONSENT = "¿Has leído la información del estudio y aceptas participar voluntariamente?"
COL_EDAD = "¿Tienes 18 años o más?"
COL_MATRIC = "¿Estás matriculado/a en la UNSAAC en el semestre actual?"
COL_AREA = "¿A qué área pertenece tu escuela profesional?"
COL_SEMESTRE = "¿En qué rango de semestre te encuentras?"
COL_TEXTO = "Cuéntanos con tus propias palabras una situación de tu vida universitaria que quieras compartir."
COL_CLAVE = "Si deseas poder retirar tu relato más adelante, crea una palabra clave."
COL_ETQ_TXT = "etiqueta_texto"
COL_ETQ = "etiqueta"

NOMBRE_CORTO = OrderedDict([
    (COL_FECHA, "fecha"), (COL_CONSENT, "consentimiento"), (COL_EDAD, "mayor_edad"),
    (COL_MATRIC, "matriculado"), (COL_AREA, "area"), (COL_SEMESTRE, "semestre"),
    (COL_TEXTO, "texto"), (COL_CLAVE, "clave_retiro"), (COL_ETQ_TXT, "etiqueta_texto"),
    (COL_ETQ, "etiqueta"),
])

MIN_PALABRAS = 5          # relatos con menos palabras no tienen contexto suficiente
SIN_RESPUESTA = "No respondió"

# Motivos de descarte en el orden en que se aplican (cada fila cuenta solo en el
# primer filtro que no supera).
MOTIVOS = OrderedDict([
    ("sin_consentimiento", "No aceptó participar"),
    ("menor_o_sin_edad", "Menor de edad o sin respuesta de edad"),
    ("no_matriculado", "No matriculado o sin respuesta de matrícula"),
    ("duplicado_fila", "Duplicado exacto (doble envío)"),
    ("texto_vacio", "Relato vacío (nulo en el texto)"),
    ("texto_prueba", "Texto de prueba o relleno"),
    ("ambiguo", "Información insuficiente para etiquetar"),
    ("etiqueta_nula", "Sin etiqueta por otro motivo"),
    ("corrupto", "Caracteres corruptos"),
    ("muy_corto", f"Menos de {MIN_PALABRAS} palabras"),
    ("duplicado_texto", "Relato duplicado tras anonimizar"),
    ("etiqueta_contradictoria", "Relato duplicado con etiquetas contradictorias"),
])

# ---------------------------------------------------------------------------
# Anonimización
# ---------------------------------------------------------------------------
RE_CORREO = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_USUARIO = re.compile(r"(?<![\w@])@\w{2,}")
RE_TELEFONO = re.compile(r"(?<!\d)(?:\+?51[ -]?)?9\d{2}[ -]?\d{3}[ -]?\d{3}(?!\d)")
RE_DNI = re.compile(r"(?<!\d)\d{8}(?!\d)")
RE_CODIGO = re.compile(r"(?<!\d)\d{6}(?!\d)")
# Números largos o tokens con 5+ dígitos mezclados con letras (p. ej. "1s86698").
RE_NUMERO_LARGO = re.compile(r"\b(?=(?:\w*?\d){5})\w+\b")

DISPARADORES_NOMBRE = (
    r"profesora?|profe|docente|ingenier[oa]|ing\.|doctora?|dra?\.|licenciad[oa]|lic\.|"
    r"amig[oa]|compañer[oa]|companer[oa]|tutora?|jef[ea]|director[a]?|decan[oa]|"
    r"señor[a]?|senor[a]?|sr\.|sra\.|mag\.|magíster|magister"
)
RE_TRAS_DISPARADOR = re.compile(
    rf"\b(?:{DISPARADORES_NOMBRE})\s+([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)\b", re.IGNORECASE
)
# Palabras con mayúscula que pueden seguir a un disparador y NO son nombres.
NO_NOMBRES = {
    "El", "La", "Los", "Las", "Un", "Una", "De", "Del", "En", "Y", "Que", "Me", "Mi",
    "Se", "Le", "Lo", "No", "Si", "Sí", "Pero", "Cuando", "Por", "Para", "Con", "Al",
    "Es", "Fue", "Eso", "Esto", "Hace", "Estaba", "Otra", "Otro", "Nos", "Ya", "Muy",
    "Siempre", "Nunca", "Solo", "También", "Tambien", "Así", "Asi", "Hola", "Bueno",
}
MIN_FREC_NOMBRE = 3
# Nombres detectados que también son palabras comunes del español: solo se
# reemplazan cuando siguen a un título o trato ("profe flores", "amiga rosa").
PALABRAS_COMUNES = {"quise", "flores", "flore", "fores", "rosa", "lucia", "maman", "rosas", "luz",
                    "pilar", "paz", "mar", "sol", "angel", "cruz", "leon", "nieves", "campos"}

# ---------------------------------------------------------------------------
# Normalización de texto
# ---------------------------------------------------------------------------
RE_ESPACIOS = re.compile(r"\s+")
RE_MARCADOR = re.compile(r"\[[A-Z]+\]")
RE_NO_LETRA = re.compile(r"[^a-zñ ]+")
RE_RISA = re.compile(r"\b(?:j[aeij]){2,}j?\b|\bx+d+\b")
RE_PRUEBA = re.compile(r"\bprueba\b.*\b123\b|\bhola hola hola\b|\basdf|\bqwerty")
RE_CORRUPTO = re.compile(r"Ã.|â€|�")

# Abreviaturas frecuentes de chat (solo se expanden en el texto procesado).
ABREVIATURAS = {
    "q": "que", "k": "que", "xq": "porque", "pq": "porque", "porq": "porque",
    "x": "por", "pa": "para", "tmb": "también", "tb": "también", "tbn": "también",
    "nd": "nada", "dnd": "donde", "msj": "mensaje", "msjs": "mensajes",
    "profe": "profesor", "profes": "profesores", "uni": "universidad",
}

# Palabras vacías del español (lista de Snowball, la misma que usa NLTK).
STOPWORDS = set("""
de la que el en y a los del se las por un para con no una su al lo como más pero
sus le ya o este sí porque esta entre cuando muy sin sobre también me hasta hay
donde quien desde todo nos durante todos uno les ni contra otros ese eso ante
ellos e esto mí antes algunos qué unos yo otro otras otra él tanto esa estos mucho
quienes nada muchos cual poco ella estar estas algunas algo nosotros mi mis tú te
ti tu tus ellas nosotras vosotros vosotras os mío mía míos mías tuyo tuya tuyos
tuyas suyo suya suyos suyas nuestro nuestra nuestros nuestras vuestro vuestra
vuestros vuestras esos esas estoy estás está estamos estáis están esté estés
estemos estéis estén estaré estarás estará estaremos estaréis estarán estaría
estarías estaríamos estaríais estarían estaba estabas estábamos estabais estaban
estuve estuviste estuvo estuvimos estuvisteis estuvieron estuviera estuvieras
estuviéramos estuvierais estuvieran estuviese estuvieses estuviésemos estuvieseis
estuviesen estando estado estada estados estadas estad he has ha hemos habéis han
haya hayas hayamos hayáis hayan habré habrás habrá habremos habréis habrán habría
habrías habríamos habríais habrían había habías habíamos habíais habían hube
hubiste hubo hubimos hubisteis hubieron hubiera hubieras hubiéramos hubierais
hubieran hubiese hubieses hubiésemos hubieseis hubiesen habiendo habido habida
habidos habidas soy eres es somos sois son sea seas seamos seáis sean seré serás
será seremos seréis serán sería serías seríamos seríais serían era eras éramos
erais eran fui fuiste fue fuimos fuisteis fueron fuera fueras fuéramos fuerais
fueran fuese fueses fuésemos fueseis fuesen siendo sido tengo tienes tiene tenemos
tenéis tienen tenga tengas tengamos tengáis tengan tendré tendrás tendrá tendremos
tendréis tendrán tendría tendrías tendríamos tendríais tendrían tenía tenías
teníamos teníais tenían tuve tuviste tuvo tuvimos tuvisteis tuvieron tuviera
tuvieras tuviéramos tuvierais tuvieran tuviese tuvieses tuviésemos tuvieseis
tuviesen teniendo tenido tenida tenidos tenidas tened
""".split())
# Las negaciones cambian el sentido de un relato ("no quería", "sin que ella
# pidiera"), así que se conservan aunque figuren en la lista de Snowball.
NEGACIONES = {"no", "ni", "nada", "nadie", "nunca", "sin", "tampoco", "jamás", "contra"}
STOPWORDS -= NEGACIONES
STOPWORDS_SIN_TILDE = None  # se calcula al iniciar


def quitar_tildes(t: str) -> str:
    """Quita tildes y diéresis, pero conserva la ñ."""
    t = t.replace("ñ", "\0").replace("Ñ", "\1")
    t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    return t.replace("\0", "ñ").replace("\1", "Ñ")


def quitar_emojis(t: str) -> tuple[str, int]:
    n = 0
    salida = []
    for c in t:
        cat = unicodedata.category(c)
        if cat in ("So", "Cs", "Co", "Cn") or c in ("‍", "️", "︎"):
            n += cat != "Cn" and c not in ("‍", "️", "︎")
            continue
        if cat == "Cc" and c not in "\n\t":
            continue
        salida.append(c)
    return "".join(salida), n


TITULOS = ["profesor", "profesora", "profe", "docente", "ingeniero", "ingeniera", "ing.", "doctor",
           "doctora", "dr.", "dra.", "licenciado", "licenciada", "lic.", "amigo", "amiga", "compañero",
           "compañera", "companero", "companera", "tutor", "tutora", "jefe", "jefa", "director",
           "directora", "decano", "decana", "señor", "señora", "senor", "senora", "sr.", "sra.", "mag.",
           "magister", "magíster"]
_cache_titulo: dict[str, bool] = {}


def es_titulo(palabra: str) -> bool:
    """True si la palabra es un título o trato, aunque tenga un error de tipeo."""
    w = palabra.lower()
    r = _cache_titulo.get(w)
    if r is None:
        r = w in TITULOS or (len(w) >= 4 and any(
            difflib.SequenceMatcher(None, w, t).ratio() >= 0.75 for t in TITULOS if len(t) >= 4))
        _cache_titulo[w] = r
    return r


_cache_lema: dict[str, str] = {}


def lematizar(tok: str) -> str:
    if simplemma is None:
        return tok
    lema = _cache_lema.get(tok)
    if lema is None:
        lema = simplemma.lemmatize(tok, lang="es").lower()
        _cache_lema[tok] = lema
    return lema


def procesar(texto: str) -> str:
    """Texto para TF-IDF y exploración: minúsculas, sin marcadores, abreviaturas
    expandidas, lematizado, sin tildes, sin signos, sin palabras vacías."""
    t = RE_MARCADOR.sub(" ", texto).lower()
    t = RE_RISA.sub(" ", t)
    t = re.sub(r"[^\wñáéíóúü ]+", " ", t)
    toks = [ABREVIATURAS.get(w, w) for w in t.split()]
    toks = [w for w in toks if w not in STOPWORDS]                 # con tildes
    toks = [lematizar(w) for w in toks]
    toks = [RE_NO_LETRA.sub("", quitar_tildes(w)) for w in toks]
    toks = [w for w in toks if len(w) > 1 and w not in STOPWORDS_SIN_TILDE]
    return " ".join(toks)


def clave_duplicado(texto: str) -> bytes:
    t = quitar_tildes(texto.lower())
    t = re.sub(r"[^a-zñ0-9\[\] ]+", " ", t)
    return hashlib.blake2b(RE_ESPACIOS.sub(" ", t).strip().encode(), digest_size=16).digest()

# ---------------------------------------------------------------------------
# Trabajo por relato (se reparte entre procesos)
# ---------------------------------------------------------------------------
_RE_NOMBRES = _RE_NOMBRES_CTX = None   # se fijan en main(), tras el perfilado


def _iniciar_proceso(stopwords_sin_tilde, re_nombres, re_nombres_ctx) -> None:
    global STOPWORDS_SIN_TILDE, _RE_NOMBRES, _RE_NOMBRES_CTX
    STOPWORDS_SIN_TILDE, _RE_NOMBRES, _RE_NOMBRES_CTX = stopwords_sin_tilde, re_nombres, re_nombres_ctx


def anonimizar(texto: str) -> tuple[str, list[tuple[str, int]]]:
    """Reemplaza los datos personales; devuelve el texto y los reemplazos por tipo."""
    conteos = []
    for nombre, patron, marcador in (
        ("correo", RE_CORREO, "[CORREO]"), ("url", RE_URL, "[URL]"),
        ("usuario", RE_USUARIO, "[USUARIO]"), ("telefono", RE_TELEFONO, "[TELEFONO]"),
        ("dni", RE_DNI, "[DNI]"), ("codigo", RE_CODIGO, "[CODIGO]"),
        ("numero_largo", RE_NUMERO_LARGO, "[NUMERO]"),
    ):
        texto, k = patron.subn(marcador, texto)
        if k:
            conteos.append((nombre, k))
    k = 0
    if _RE_NOMBRES is not None:
        texto, k1 = _RE_NOMBRES.subn("[PERSONA]", texto)
        k += k1
    if _RE_NOMBRES_CTX is not None:
        texto, k2 = _RE_NOMBRES_CTX.subn(
            lambda m: m.group(1) + "[PERSONA]" if es_titulo(m.group(2)) else m.group(0), texto)
        k += k2
    if k:
        conteos.append(("persona", k))
    return texto, conteos


def transformar(texto: str):
    """Todo lo que depende solo del texto del relato: anonimización, emojis, clave de
    duplicado y texto procesado para TF-IDF."""
    texto_anon, conteos = anonimizar(texto)
    texto_beto, k_emoji = quitar_emojis(texto_anon)
    texto_beto = RE_ESPACIOS.sub(" ", texto_beto).strip()
    return conteos, texto_beto, k_emoji, clave_duplicado(texto_beto), procesar(texto_beto)


def filas_transformadas(lector, i_texto: int, n_cab: int, pool, bloque: int = 20_000):
    """Devuelve (fila, transformar(texto)) en el orden del archivo. Mientras el proceso
    principal recorre un bloque, los demás procesos ya preparan el siguiente."""
    def textos(b):
        return [f[i_texto].strip() if len(f) == n_cab else "" for f in b]

    pendiente = None
    while True:
        b = list(itertools.islice(lector, bloque))
        if pool is None:
            if not b:
                return
            yield from zip(b, map(transformar, textos(b)))
            continue
        nuevo = (b, pool.map_async(transformar, textos(b), chunksize=500)) if b else None
        if pendiente is not None:
            yield from zip(pendiente[0], pendiente[1].get())
        if nuevo is None:
            return
        pendiente = nuevo



# ---------------------------------------------------------------------------
# Utilidades de salida
# ---------------------------------------------------------------------------
def escribir_csv(ruta: Path, cabecera: list[str], filas) -> None:
    with ruta.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        w.writerows(filas)


def fmt_miles(n) -> str:
    """Formato de miles con espacio fino de LaTeX (1\\,000\\,000)."""
    if isinstance(n, float):
        return f"{n:.1f}".replace(".", "{,}")
    s = f"{n:,}"
    return s.replace(",", "\\,") if n >= 10000 else s.replace(",", "")


def pct(a, b) -> str:
    return f"{100 * a / b:.1f}".replace(".", "{,}") if b else "0{,}0"


def tex_escape(s: str) -> str:
    return (s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%")
             .replace("_", "\\_").replace("#", "\\#").replace("$", "\\$")
             .replace("{", "\\{").replace("}", "\\}").replace("[", "{[}").replace("]", "{]}"))


def tabla_tex(ruta: Path, caption: str, label: str, columnas: str, cabecera: list[str],
              filas: list[list[str]], nota: str, total: list[str] | None = None) -> None:
    lineas = [
        "\\begin{table}[H]", "\\begin{threeparttable}", f"\\caption{{{caption}}}",
        f"\\label{{{label}}}", "\\renewcommand{\\arraystretch}{1.2}",
        f"\\begin{{tabular}}{{@{{}}{columnas}@{{}}}}", "\\toprule",
        " & ".join(f"\\textbf{{{c}}}" for c in cabecera) + " \\\\", "\\midrule",
    ]
    lineas += [" & ".join(f) + " \\\\" for f in filas]
    if total:
        lineas += ["\\midrule", " & ".join(total) + " \\\\"]
    lineas += ["\\bottomrule", "\\end{tabular}", "\\begin{tablenotes}",
               f"\\item \\textit{{Nota.}} {nota}", "\\end{tablenotes}",
               "\\end{threeparttable}", "\\end{table}", ""]
    ruta.write_text("\n".join(lineas), encoding="utf-8")


def cuantiles(valores: list[int]) -> dict:
    v = sorted(valores)
    q1, med, q3 = statistics.quantiles(v, n=4, method="inclusive")
    iqr = q3 - q1
    return {"n": len(v), "min": v[0], "q1": q1, "mediana": med, "q3": q3, "max": v[-1],
            "media": statistics.fmean(v), "desv": statistics.pstdev(v), "iqr": iqr,
            "lim_inf": q1 - 1.5 * iqr, "lim_sup": q3 + 1.5 * iqr,
            "p99": v[min(len(v) - 1, int(0.99 * len(v)))]}


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main() -> None:
    global STOPWORDS_SIN_TILDE
    STOPWORDS_SIN_TILDE = {quitar_tildes(w) for w in STOPWORDS}

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", default="corpus/formulario_etiquetado.csv")
    ap.add_argument("--salida-datos", default="corpus/limpio")
    ap.add_argument("--salida-resultados", default="resultados/01_limpieza")
    ap.add_argument("--procesos", type=int, default=os.cpu_count() or 1,
                    help="procesos para el trabajo por relato (1 = sin paralelizar)")
    args = ap.parse_args()
    if simplemma is None:
        sys.exit("No se pudo cargar simplemma, que hace falta para lematizar el texto procesado.\n"
                 f"  Motivo: {_ERROR_SIMPLEMMA}\n"
                 "  Instálelo (pip install -r requirements.txt) en un Python que tenga el módulo lzma.")

    entrada = Path(args.entrada)
    out_d = Path(args.salida_datos)
    out_r = Path(args.salida_resultados)
    (out_r / "tablas").mkdir(parents=True, exist_ok=True)
    (out_r / "figuras_datos").mkdir(parents=True, exist_ok=True)
    out_d.mkdir(parents=True, exist_ok=True)

    log_lineas: list[str] = []

    def log(msg: str) -> None:
        linea = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(linea, flush=True)
        log_lineas.append(linea)

    t0 = time.time()
    log(f"Entrada: {entrada} ({entrada.stat().st_size / 1e6:.1f} MB)")
    log("Lematización: " + ("simplemma " + getattr(simplemma, "__version__", "")
                             if simplemma else "NO disponible (instalar simplemma)"))

    # =====================================================================
    # PASO 1 — Perfilado inicial (primera lectura)
    # =====================================================================
    with entrada.open(encoding="utf-8", newline="") as f:
        lector = csv.reader(f)
        cabecera = next(lector)
        faltan = [c for c in NOMBRE_CORTO if c not in cabecera]
        if faltan:
            sys.exit(f"Faltan columnas en el CSV: {faltan}")
        idx = {c: cabecera.index(c) for c in NOMBRE_CORTO}
        n_total = 0
        nulos = Counter()
        valores = {c: Counter() for c in (COL_CONSENT, COL_EDAD, COL_MATRIC, COL_AREA,
                                          COL_SEMESTRE, COL_ETQ_TXT, COL_ETQ)}
        candidatos_nombre = Counter()
        fechas_ordenadas = True
        fecha_prev = None
        fecha_min = fecha_max = None
        filas_mal = 0
        for fila in lector:
            n_total += 1
            if len(fila) != len(cabecera):
                filas_mal += 1
                continue
            for c, i in idx.items():
                if fila[i].strip() == "":
                    nulos[c] += 1
            for c in valores:
                valores[c][fila[idx[c]]] += 1
            fecha = datetime.strptime(fila[idx[COL_FECHA]], "%d/%m/%Y %H:%M:%S")
            if fecha_prev and fecha < fecha_prev:
                fechas_ordenadas = False
            fecha_prev = fecha
            fecha_min = fecha if fecha_min is None or fecha < fecha_min else fecha_min
            fecha_max = fecha if fecha_max is None or fecha > fecha_max else fecha_max
            texto = fila[idx[COL_TEXTO]]
            if texto:
                for m in RE_TRAS_DISPARADOR.finditer(texto):
                    candidatos_nombre[m.group(1)] += 1
    # Solo palabras con forma de nombre propio (Mayúscula + minúsculas); se
    # reemplazan también sus variantes en mayúsculas ("RAMIREZ").
    nombres = sorted(w for w, k in candidatos_nombre.items()
                     if k >= MIN_FREC_NOMBRE and w not in NO_NOMBRES
                     and w[0].isupper() and w[1:].islower())
    libres = [w for w in nombres if w.lower() not in PALABRAS_COMUNES]
    ambiguos = [w for w in nombres if w.lower() in PALABRAS_COMUNES]
    re_nombres = (re.compile(r"\b(?:" + "|".join(map(re.escape, libres)) + r")\b", re.IGNORECASE)
                  if libres else None)
    # Para los ambiguos se mira la palabra anterior, tolerando errores de tipeo
    # ("profsor", "docentte", "rpofe"): basta con que se parezca a un título.
    re_nombres_ctx = (re.compile(r"(\b([\w.]+)\s+)(?:" + "|".join(map(re.escape, ambiguos)) + r")\b",
                                 re.IGNORECASE) if ambiguos else None)
    log(f"Perfilado: {n_total} filas, {len(cabecera)} columnas, {filas_mal} filas mal formadas; "
        f"fechas {fecha_min} a {fecha_max} ({'ordenadas' if fechas_ordenadas else 'NO ordenadas'})")
    log(f"Nombres propios detectados tras títulos/trato ({len(nombres)}): {', '.join(nombres)}")
    log(f"  de ellos, también palabras comunes (solo tras título/trato): {', '.join(ambiguos)}")

    perfil = []
    for c, corto in NOMBRE_CORTO.items():
        tipo = {"fecha": "Fecha y hora", "texto": "Texto libre", "clave_retiro": "Texto corto (sensible)",
                "etiqueta": "Binaria (variable objetivo)", "etiqueta_texto": "Categórica (variable objetivo)"
                }.get(corto, "Categórica")
        distintos = len(valores[c]) - (1 if "" in valores[c] else 0) if c in valores else "-"
        perfil.append([corto, tipo, nulos[c], f"{100 * nulos[c] / n_total:.1f}", distintos])
    escribir_csv(out_r / "perfilado_inicial.csv", ["variable", "tipo", "nulos", "pct_nulos", "valores_distintos"], perfil)
    escribir_csv(out_r / "valores_categoricos.csv", ["variable", "valor", "frecuencia"],
                 [[NOMBRE_CORTO[c], v if v else "(vacío)", k] for c, cnt in valores.items()
                  for v, k in cnt.most_common()])

    # =====================================================================
    # PASO 2 — Limpieza (segunda lectura, fila por fila)
    # =====================================================================
    descartes = Counter()
    descartes_area = Counter()
    anon_reemplazos = Counter()
    anon_textos = Counter()
    emojis_textos = 0
    emojis_total = 0
    vistos_fila: set[bytes] = set()
    vistos_texto: dict[bytes, str] = {}
    etiqueta_por_texto: dict[bytes, str] = {}
    contradicciones = 0
    palabras_conservados: list[int] = []
    palabras_antes: list[int] = []
    tokens_proc: list[int] = []
    clases_antes = Counter()
    clases_despues = Counter()
    cat_imputadas = Counter()
    conservados = 0

    ids_emoji: set[str] = set()
    claves_contradictorias: set[bytes] = set()
    f_limpio = (out_d / "corpus_limpio.tmp.csv").open("w", newline="", encoding="utf-8")
    f_desc = (out_d / "descartes.csv").open("w", newline="", encoding="utf-8")
    f_amb = (out_d / "ambiguos.csv").open("w", newline="", encoding="utf-8")
    f_clave = (out_d / "claves_retiro.csv").open("w", newline="", encoding="utf-8")
    w_limpio, w_desc, w_amb, w_clave = (csv.writer(x) for x in (f_limpio, f_desc, f_amb, f_clave))
    w_limpio.writerow(["id_relato", "fecha", "area", "semestre", "texto", "texto_procesado",
                       "n_palabras", "n_tokens_procesados", "etiqueta", "etiqueta_texto"])
    w_desc.writerow(["id_relato", "motivo"])
    w_amb.writerow(["id_relato", "fecha", "area", "semestre", "texto"])
    w_clave.writerow(["id_relato", "clave_retiro"])

    # El trabajo que depende solo del texto de cada relato (anonimizar, quitar emojis,
    # clave de duplicado y texto procesado) se reparte entre varios procesos. Las
    # decisiones que dependen del orden de llegada (duplicados) se toman aquí, en un
    # solo proceso y en el mismo orden, así que el resultado no cambia.
    globales = (STOPWORDS_SIN_TILDE, re_nombres, re_nombres_ctx)
    _iniciar_proceso(*globales)
    i_texto, n_cab = idx[COL_TEXTO], len(cabecera)
    procesos = max(1, args.procesos)
    pool = (multiprocessing.get_context("fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn")
            .Pool(procesos, initializer=_iniciar_proceso, initargs=globales) if procesos > 1 else None)
    log(f"Procesos para el trabajo por relato: {procesos}")

    with entrada.open(encoding="utf-8", newline="") as f:
        lector = csv.reader(f)
        next(lector)
        for n, (fila, transformado) in enumerate(filas_transformadas(lector, i_texto, n_cab, pool), start=1):
            id_rel = f"R{n:07d}"
            if n % 200000 == 0:
                log(f"  ... {n} filas procesadas")
            if len(fila) != len(cabecera):
                descartes["corrupto"] += 1
                w_desc.writerow([id_rel, "corrupto"])
                continue
            g = {corto: fila[idx[c]] for c, corto in NOMBRE_CORTO.items()}
            motivo = None

            # -- Criterios de inclusión (ética): equivalen a "valores imposibles
            #    por dominio": el relato no puede usarse sin estos requisitos.
            if g["consentimiento"] != "Acepto":
                motivo = "sin_consentimiento"
            elif g["mayor_edad"] != "Sí":
                motivo = "menor_o_sin_edad"
            elif g["matriculado"] != "Sí":
                motivo = "no_matriculado"

            # -- Duplicado exacto de fila (mismo envío registrado dos veces)
            if motivo is None:
                h = hashlib.blake2b("\x1f".join(fila).encode(), digest_size=16).digest()
                if h in vistos_fila:
                    motivo = "duplicado_fila"
                else:
                    vistos_fila.add(h)

            texto = g["texto"].strip()
            if motivo is None and g["clave_retiro"].strip():
                w_clave.writerow([id_rel, g["clave_retiro"].strip()])

            # -- Nulos en el texto y en la variable objetivo: no se imputan.
            if motivo is None and not texto:
                motivo = "texto_vacio"
            if motivo is None and RE_PRUEBA.search(texto.lower()):
                motivo = "texto_prueba"
            if motivo is None and g["etiqueta"] not in ("0", "1"):
                motivo = "ambiguo" if g["etiqueta_texto"] == "Información insuficiente" else "etiqueta_nula"
            if motivo is None and RE_CORRUPTO.search(texto):
                motivo = "corrupto"

            if motivo is None or motivo in ("ambiguo",):
                conteos_anon, texto_beto, k_emoji, hk, proc = transformado
                for nombre, k in conteos_anon:
                    anon_reemplazos[nombre] += k
                    anon_textos[nombre] += 1
            if motivo == "ambiguo":
                w_amb.writerow([id_rel, g["fecha"], g["area"] or SIN_RESPUESTA,
                                g["semestre"] or SIN_RESPUESTA, texto_beto])

            if motivo is None:
                clases_antes[g["etiqueta"]] += 1
                n_pal = len(texto_beto.split())
                palabras_antes.append(n_pal)
                if n_pal < MIN_PALABRAS:
                    motivo = "muy_corto"

            # -- Duplicado de relato: se compara el texto ya anonimizado y
            #    normalizado; se conserva la primera aparición (orden de llegada).
            if motivo is None:
                if hk in vistos_texto:
                    motivo = "duplicado_texto"
                    if etiqueta_por_texto[hk] != g["etiqueta"]:
                        contradicciones += 1
                        claves_contradictorias.add(hk)
                else:
                    vistos_texto[hk] = id_rel
                    etiqueta_por_texto[hk] = g["etiqueta"]

            if motivo is not None:
                descartes[motivo] += 1
                descartes_area[(g["area"] or SIN_RESPUESTA, motivo)] += 1
                w_desc.writerow([id_rel, motivo])
                continue

            # -- Fila que supera todos los filtros (archivo temporal)
            if k_emoji:
                ids_emoji.add(id_rel)
            area = g["area"].strip() or SIN_RESPUESTA
            semestre = g["semestre"].strip() or SIN_RESPUESTA
            n_tok = len(proc.split())
            w_limpio.writerow([id_rel, g["fecha"], area, semestre, texto_beto, proc,
                               n_pal, n_tok, g["etiqueta"], g["etiqueta_texto"]])

    f_limpio.close()
    if pool is not None:
        pool.close()
        pool.join()

    # -- Etiquetas contradictorias: si dos copias del mismo relato tienen
    #    etiquetas distintas, no se sabe cuál es la correcta; se elimina también
    #    la copia que se había conservado.
    ids_contra = {vistos_texto[h] for h in claves_contradictorias}
    ruta_tmp = out_d / "corpus_limpio.tmp.csv"
    ruta_final = out_d / "corpus_limpio.csv"
    with ruta_tmp.open(encoding="utf-8", newline="") as fi, \
            ruta_final.open("w", encoding="utf-8", newline="") as fo:
        lec = csv.reader(fi)
        esc = csv.writer(fo)
        cab = next(lec)
        esc.writerow(cab)
        for fila in lec:
            if fila[0] in ids_contra:
                descartes["etiqueta_contradictoria"] += 1
                w_desc.writerow([fila[0], "etiqueta_contradictoria"])
                continue
            esc.writerow(fila)
            conservados += 1
            palabras_conservados.append(int(fila[6]))
            tokens_proc.append(int(fila[7]))
            clases_despues[fila[8]] += 1
            if fila[2] == SIN_RESPUESTA:
                cat_imputadas["area"] += 1
            if fila[3] == SIN_RESPUESTA:
                cat_imputadas["semestre"] += 1
            if fila[0] in ids_emoji:
                emojis_textos += 1
    ruta_tmp.unlink()
    emojis_total = emojis_textos
    for x in (f_desc, f_amb, f_clave):
        x.close()
    log(f"Limpieza terminada: {conservados} relatos conservados de {n_total} "
        f"({time.time() - t0:.0f} s)")

    # =====================================================================
    # PASO 3 — Atípicos de longitud (IQR, solo detección)
    # =====================================================================
    q = cuantiles(palabras_conservados)
    atip_sup = sum(1 for v in palabras_conservados if v > q["lim_sup"])
    atip_inf = sum(1 for v in palabras_conservados if v < q["lim_inf"])
    qt = cuantiles(tokens_proc)
    log(f"Longitud (palabras): Q1={q['q1']} mediana={q['mediana']} Q3={q['q3']} "
        f"límites=[{q['lim_inf']}, {q['lim_sup']}] atípicos: {atip_inf} bajos, {atip_sup} altos")

    # =====================================================================
    # PASO 4 — Archivos de resultados
    # =====================================================================
    # Embudo
    grupos = [
        ("Criterios de inclusión", ["sin_consentimiento", "menor_o_sin_edad", "no_matriculado"]),
        ("Duplicados exactos de fila", ["duplicado_fila"]),
        ("Relatos vacíos", ["texto_vacio"]),
        ("Textos de prueba", ["texto_prueba"]),
        ("Sin etiqueta binaria", ["ambiguo", "etiqueta_nula"]),
        ("Corruptos o muy cortos", ["corrupto", "muy_corto"]),
        ("Relatos duplicados", ["duplicado_texto"]),
        ("Etiquetas contradictorias", ["etiqueta_contradictoria"]),
    ]
    restantes = n_total
    embudo = [["Formulario original", 0, n_total]]
    for nombre, motivos in grupos:
        k = sum(descartes[m] for m in motivos)
        restantes -= k
        embudo.append([nombre, k, restantes])
    assert restantes == conservados, (restantes, conservados)
    escribir_csv(out_r / "embudo_limpieza.csv", ["etapa", "eliminados", "restantes"], embudo)
    escribir_csv(out_r / "figuras_datos" / "embudo.csv", ["x", "etapa", "eliminados", "restantes", "rotulo"],
                 [[i, e[0], e[1], e[2], (("$-$" + fmt_miles(e[1])) if i else fmt_miles(e[2])).replace("\\,", "\\thinspace ")]
                  for i, e in enumerate(embudo)])

    escribir_csv(out_r / "descartes_por_motivo.csv", ["codigo", "motivo", "textos", "pct_del_total"],
                 [[m, d, descartes[m], f"{100 * descartes[m] / n_total:.2f}"] for m, d in MOTIVOS.items()])

    escribir_csv(out_r / "anonimizacion.csv", ["tipo", "reemplazos", "relatos_afectados"],
                 [[k, anon_reemplazos[k], anon_textos[k]] for k in
                  ("correo", "url", "usuario", "telefono", "dni", "codigo", "numero_largo", "persona")])

    escribir_csv(out_r / "longitud_resumen.csv", ["medida", "palabras", "tokens_procesados"],
                 [[k, round(q[k], 2), round(qt[k], 2)] for k in q])
    hist = Counter(palabras_conservados)
    escribir_csv(out_r / "figuras_datos" / "histograma_palabras.csv", ["palabras", "relatos"],
                 sorted(hist.items()))
    escribir_csv(out_r / "figuras_datos" / "nulos.csv", ["variable", "pct"],
                 [[p[0].replace("_", " "), p[3]] for p in perfil])
    escribir_csv(out_r / "clases.csv", ["clase", "antes_dedup", "final", "pct_final"],
                 [[c, clases_antes[c], clases_despues[c], f"{100 * clases_despues[c] / conservados:.1f}"]
                  for c in ("0", "1")])

    # ---- Tablas LaTeX ------------------------------------------------------
    T = out_r / "tablas"
    tabla_tex(T / "tab_perfilado.tex", "Perfilado Inicial del Formulario", "tab:perfilado",
              "L{3.3cm} L{5.2cm} r r r",
              ["Variable", "Tipo", "Nulos", "\\%", "Distintos"],
              [[tex_escape(p[0]), p[1], fmt_miles(p[2]), p[3].replace(".", "{,}"), str(p[4])] for p in perfil],
              f"$N = {fmt_miles(n_total)}$ filas y $p = {len(cabecera)}$ columnas. "
              "Se considera nulo un campo vacío. Elaboración propia.")

    filas_desc = [[d, fmt_miles(descartes[m]), pct(descartes[m], n_total)] for m, d in MOTIVOS.items()]
    tabla_tex(T / "tab_descartes.tex", "Registros Eliminados según el Motivo", "tab:descartes",
              "L{9.0cm} r r", ["Motivo", "Registros", "\\% del total"], filas_desc,
              "Cada registro se cuenta solo en el primer filtro que no supera, en el orden de la tabla. "
              "Elaboración propia.",
              total=["Total eliminados", fmt_miles(sum(descartes.values())),
                     pct(sum(descartes.values()), n_total)])

    tabla_tex(T / "tab_embudo.tex", "Resumen de la Limpieza", "tab:embudo", "L{7.5cm} r r",
              ["Etapa", "Eliminados", "Registros restantes"],
              [[e[0], fmt_miles(e[1]) if i else "--", fmt_miles(e[2])] for i, e in enumerate(embudo)],
              "Elaboración propia.",
              total=["\\textbf{Corpus limpio}", "", f"\\textbf{{{fmt_miles(conservados)}}}"])

    nombres_anon = {"correo": "Correos electrónicos", "url": "Enlaces", "usuario": "Usuarios (@)",
                    "telefono": "Números de celular", "dni": "Números de DNI",
                    "codigo": "Códigos de estudiante (6 dígitos)", "numero_largo": "Otros números largos",
                    "persona": "Nombres y apellidos"}
    marcadores = {"correo": "[CORREO]", "url": "[URL]", "usuario": "[USUARIO]", "telefono": "[TELEFONO]",
                  "dni": "[DNI]", "codigo": "[CODIGO]", "numero_largo": "[NUMERO]", "persona": "[PERSONA]"}
    tabla_tex(T / "tab_anonimizacion.tex", "Datos Personales Reemplazados en la Anonimización",
              "tab:anonimizacion", "L{5.6cm} L{3.0cm} r r",
              ["Dato personal", "Marcador", "Reemplazos", "Relatos"],
              [[nombres_anon[k], f"\\texttt{{{tex_escape(marcadores[k])}}}", fmt_miles(anon_reemplazos[k]),
                fmt_miles(anon_textos[k])] for k in nombres_anon],
              "Se cuentan los relatos conservados y los ambiguos. Elaboración propia.")

    tabla_tex(T / "tab_nulos.tex", "Valores Nulos y Acción Tomada", "tab:nulos",
              "L{3.2cm} r r L{8.6cm}", ["Variable", "Nulos", "\\%", "Acción"],
              [[tex_escape(p[0]), fmt_miles(p[2]), p[3].replace(".", "{,}"), acc] for p, acc in zip(perfil, [
                  "Sin acción", "Sin acción", "Excluir registro (criterio de inclusión)",
                  "Excluir registro (criterio de inclusión)",
                  "Categoría «No respondió»; no se imputa", "Categoría «No respondió»; no se imputa",
                  "Eliminar registro; no se imputa", "Se separa a un archivo restringido",
                  "Eliminar registro; no se imputa", "Eliminar registro; no se imputa"])],
              "Porcentajes sobre el formulario original. Elaboración propia.")

    tabla_tex(T / "tab_longitud.tex", "Longitud de los Relatos del Corpus Limpio", "tab:longitud",
              "L{6.0cm} r r", ["Medida", "Palabras", "Tokens procesados"],
              [[nom, fmt_miles(round(q[k], 1)) if isinstance(q[k], float) else fmt_miles(q[k]),
                fmt_miles(round(qt[k], 1)) if isinstance(qt[k], float) else fmt_miles(qt[k])]
               for nom, k in [("Mínimo", "min"), ("Primer cuartil (Q1)", "q1"), ("Mediana", "mediana"),
                              ("Tercer cuartil (Q3)", "q3"), ("Máximo", "max"), ("Media", "media"),
                              ("Desviación estándar", "desv"), ("Rango intercuartílico (IQR)", "iqr"),
                              ("Límite superior (Q3 + 1,5 IQR)", "lim_sup"), ("Percentil 99", "p99")]],
              f"Atípicos detectados por IQR: {fmt_miles(atip_sup)} relatos por encima del límite superior "
              f"y {fmt_miles(atip_inf)} por debajo del inferior; se conservan. Elaboración propia.")

    tabla_tex(T / "tab_clases.tex", "Distribución de Clases del Corpus Limpio", "tab:clases_limpio",
              "L{6.0cm} r r", ["Clase", "Relatos", "\\%"],
              [["0: sin acoso sexual", fmt_miles(clases_despues["0"]), pct(clases_despues["0"], conservados)],
               ["1: con acoso sexual", fmt_miles(clases_despues["1"]), pct(clases_despues["1"], conservados)]],
              "Elaboración propia.",
              total=["Total", fmt_miles(conservados), "100{,}0"])

    # ---- Resumen y registro ------------------------------------------------
    resumen = {
        "fecha_ejecucion": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "lematizacion": bool(simplemma),
        "entrada": str(entrada), "filas_originales": n_total, "columnas": len(cabecera),
        "filas_mal_formadas": filas_mal, "fechas": [str(fecha_min), str(fecha_max)],
        "fechas_ordenadas": fechas_ordenadas,
        "conservados": conservados, "pct_conservado": round(100 * conservados / n_total, 2),
        "descartes": dict(descartes), "ambiguos_guardados": descartes["ambiguo"],
        "etiquetas_contradictorias_en_duplicados": contradicciones,
        "anonimizacion": {k: [anon_reemplazos[k], anon_textos[k]] for k in nombres_anon},
        "nombres_detectados": nombres, "nombres_solo_con_contexto": ambiguos,
        "emojis": {"relatos": emojis_textos, "eliminados": emojis_total},
        "categoricas_sin_respuesta": dict(cat_imputadas),
        "clases": {"antes_dedup": dict(clases_antes), "final": dict(clases_despues)},
        "longitud_palabras": {k: round(v, 2) for k, v in q.items()},
        "longitud_tokens_procesados": {k: round(v, 2) for k, v in qt.items()},
        "atipicos_longitud": {"altos": atip_sup, "bajos": atip_inf},
        "descartes_por_area": {f"{a}|{m}": k for (a, m), k in sorted(descartes_area.items())},
        "parametros": {"min_palabras": MIN_PALABRAS, "min_frec_nombre": MIN_FREC_NOMBRE,
                       "negaciones_conservadas": sorted(NEGACIONES)},
        "segundos": round(time.time() - t0, 1),
    }
    (out_r / "resumen_limpieza.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    log(f"Etiquetas contradictorias entre duplicados: {contradicciones}")
    log(f"Archivos escritos en {out_d}/ y {out_r}/")
    (out_r / "log_limpieza.txt").write_text("\n".join(log_lineas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
