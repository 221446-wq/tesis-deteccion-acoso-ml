#!/usr/bin/env python3
"""Construye, ejecuta y exporta a HTML los tres cuadernos.

Equivale a los comandos del paso 7 del LEEME. Los cuadernos 01 y 02 se ejecutan en
paralelo (son independientes: el 01 lee el corpus y el 02 lee los resultados de los
pasos 3 a 6). El 03 (discusión) se ejecuta al final, porque lee las comparaciones que
escribe el 02. Dentro de cada cuaderno, las celdas más lentas ya reparten su trabajo
entre varios hilos.

Uso (desde la carpeta raíz del proyecto):
    python scripts/ejecutar_cuadernos.py
    python scripts/ejecutar_cuadernos.py --uno-por-uno   # si el equipo tiene poca RAM
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CUADERNOS = [
    ("construir_notebook.py", "notebooks/01_limpieza_y_EDA.ipynb", "notebooks/interpretaciones.json"),
    ("construir_notebook_exp.py", "notebooks/02_experimentacion.ipynb", "notebooks/interpretaciones_exp.json"),
]
DISCUSION = ("construir_notebook_disc.py", "notebooks/03_discusion.ipynb", None)   # depende del 02


def correr(*cmd: str) -> None:
    subprocess.run(cmd, cwd=RAIZ, check=True)


def un_cuaderno(constructor: str, cuaderno: str, interpretaciones: str) -> str:
    t0 = time.time()
    correr(sys.executable, f"scripts/{constructor}", cuaderno, *([interpretaciones] if interpretaciones else []))
    correr(sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
           "--ExecutePreprocessor.timeout=-1", cuaderno)
    correr(sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", cuaderno)
    return f"{cuaderno}: {time.time() - t0:.0f} s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uno-por-uno", action="store_true", help="ejecutar los cuadernos uno detrás de otro")
    args = ap.parse_args()
    t0 = time.time()
    with ThreadPoolExecutor(1 if args.uno_por_uno else len(CUADERNOS)) as ex:
        for linea in ex.map(lambda c: un_cuaderno(*c), CUADERNOS):
            print(linea, flush=True)
    print(un_cuaderno(*DISCUSION), flush=True)
    print(f"Total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
