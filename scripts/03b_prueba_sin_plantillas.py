#!/usr/bin/env python3
"""
03b_prueba_sin_plantillas.py — Versiones del conjunto de PRUEBA sin frases plantilla.

Para la prueba de robustez se quitan de los relatos de prueba las frases plantilla
asociadas a una clase (definidas en 03_particion.py solo con datos de desarrollo):
  - variante "sin_plantillas_0": solo las fórmulas de la clase 0 (cierres como "me dio
    mucha cólera pero ya pasó"), que no describen la situación;
  - variante "sin_plantillas_todas": las de ambas clases (versión estricta; algunas frases
    de la clase 1 sí describen la conducta).
Cada texto modificado se vuelve a procesar con la MISMA función `procesar` del paso 01,
para que los modelos TF-IDF reciban la entrada en el mismo formato.

Solo usa la biblioteca estándar y simplemma, que es obligatorio, igual que en 01_limpieza.py: sin
lematizar, el texto procesado no tendría el formato con el que se entrenaron los modelos TF-IDF.
Uso:  python3 scripts/03b_prueba_sin_plantillas.py
"""
from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PART = RAIZ / "corpus" / "particiones"
csv.field_size_limit(sys.maxsize)

spec = importlib.util.spec_from_file_location("limpieza", RAIZ / "scripts" / "01_limpieza.py")
limpieza = importlib.util.module_from_spec(spec)
spec.loader.exec_module(limpieza)
limpieza.STOPWORDS_SIN_TILDE = {limpieza.quitar_tildes(w) for w in limpieza.STOPWORDS}


def patron(frases: list[str]) -> re.Pattern:
    partes = [r"\s*".join(map(re.escape, f.split())) for f in sorted(frases, key=len, reverse=True)]
    return re.compile(r"(?:" + "|".join(partes) + r")\s*[.,!?]*", re.IGNORECASE)


def main() -> None:
    if limpieza.simplemma is None:
        sys.exit("No se pudo importar simplemma (" + limpieza._ERROR_SIMPLEMMA + "). Use el mismo Python que "
                 "en 01_limpieza.py: debe tener el módulo lzma y simplemma instalado.")
    resumen = json.loads((PART / "particion_resumen.json").read_text(encoding="utf-8"))
    p0 = patron(resumen["frases_plantilla"]["clase_0"])
    ptodas = patron(resumen["frases_plantilla"]["clase_0"] + resumen["frases_plantilla"]["clase_1"])
    with (PART / "particion.csv").open(encoding="utf-8") as f:
        prueba = {r["id_relato"] for r in csv.DictReader(f) if r["conjunto"] == "prueba"}

    n = {"sin_plantillas_0": 0, "sin_plantillas_todas": 0}
    with (RAIZ / "corpus" / "limpio" / "corpus_final.csv").open(encoding="utf-8", newline="") as fi, \
            (PART / "prueba_sin_plantillas.csv").open("w", encoding="utf-8", newline="") as fo:
        esc = csv.writer(fo)
        esc.writerow(["id_relato", "variante", "texto", "texto_procesado"])
        for r in csv.DictReader(fi):
            if r["id_relato"] not in prueba:
                continue
            for variante, pat in (("sin_plantillas_0", p0), ("sin_plantillas_todas", ptodas)):
                nuevo = re.sub(r"\s+", " ", pat.sub(" ", r["texto"])).strip()
                if nuevo != r["texto"]:
                    n[variante] += 1
                    esc.writerow([r["id_relato"], variante, nuevo, limpieza.procesar(nuevo)])
    print(f"Lematización: {bool(limpieza.simplemma)} | relatos de prueba modificados: {n}")
    (PART / "prueba_sin_plantillas_resumen.json").write_text(
        json.dumps({"lematizacion": bool(limpieza.simplemma), "modificados": n, "prueba": len(prueba)}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
