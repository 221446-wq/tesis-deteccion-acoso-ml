#!/usr/bin/env python3
"""
06_predecir.py — Clasifica relatos nuevos con el modelo BETO entrenado (m*).

Aplica al relato la misma preparación que recibió el texto de entrenamiento de BETO
(anonimización de datos personales, sin emojis, espacios normalizados; ver
01_limpieza.py) y devuelve la probabilidad de que describa acoso sexual. Igual que
en la evaluación (05_beto.py), el relato se clasifica como «con acoso» si esa
probabilidad es 0,5 o mayor.

Es una herramienta de prueba del modelo entrenado con el corpus SIMULADO, no el
prototipo de la tesis ni un instrumento para decidir casos reales.

Uso:
    python scripts/06_predecir.py "el profesor me dijo que si salía con él me subía la nota"
    python scripts/06_predecir.py --archivo relatos.txt        # un relato por línea
    python scripts/06_predecir.py                               # modo interactivo
Opciones:
    --modelo modelos/beto_sin_tratamiento   (por defecto: modelos/beto_ponderacion = m*)
    --cpu                                   (no usar la GPU)
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RAIZ = Path(__file__).resolve().parent.parent
UMBRAL = 0.5
MAX_LENGTH = 256  # el mismo que en el entrenamiento (05_beto.py)


def cargar_limpieza():
    """Importa 01_limpieza.py (su nombre empieza con un número)."""
    ruta = Path(__file__).resolve().parent / "01_limpieza.py"
    spec = importlib.util.spec_from_file_location("limpieza", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def preparar(lim, texto: str) -> str:
    """Misma transformación que el texto de entrada de BETO en 01_limpieza.py.
    Los nombres propios se detectan en el propio relato: palabra con mayúscula
    después de un título o trato («el profesor Quispe»)."""
    nombres = {m.group(1) for m in lim.RE_TRAS_DISPARADOR.finditer(texto)
               if m.group(1)[0].isupper() and m.group(1)[1:].islower()
               and m.group(1) not in lim.NO_NOMBRES}
    libres = [w for w in nombres if w.lower() not in lim.PALABRAS_COMUNES]
    ambiguos = [w for w in nombres if w.lower() in lim.PALABRAS_COMUNES]
    lim._RE_NOMBRES = (re.compile(r"\b(?:" + "|".join(map(re.escape, libres)) + r")\b", re.IGNORECASE)
                       if libres else None)
    lim._RE_NOMBRES_CTX = (re.compile(r"(\b([\w.]+)\s+)(?:" + "|".join(map(re.escape, ambiguos)) + r")\b",
                                      re.IGNORECASE) if ambiguos else None)
    anon, _ = lim.anonimizar(texto)
    sin_emojis, _ = lim.quitar_emojis(anon)
    return lim.RE_ESPACIOS.sub(" ", sin_emojis).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("relatos", nargs="*", help="uno o más relatos entre comillas")
    ap.add_argument("--archivo", type=Path, help="archivo de texto con un relato por línea")
    ap.add_argument("--modelo", type=Path, default=RAIZ / "modelos" / "beto_ponderacion")
    ap.add_argument("--cpu", action="store_true", help="usar la CPU aunque haya GPU")
    a = ap.parse_args()

    if not (a.modelo / "model.safetensors").exists():
        sys.exit(f"No se encontró el modelo en {a.modelo}. Descomprima Entrega_Datos_y_Modelo.zip "
                 "en la carpeta raíz (ver README).")
    dispositivo = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    lim = cargar_limpieza()
    tok = AutoTokenizer.from_pretrained(a.modelo)
    modelo = AutoModelForSequenceClassification.from_pretrained(a.modelo).to(dispositivo).eval()
    print(f"Modelo: {a.modelo.relative_to(RAIZ) if a.modelo.is_relative_to(RAIZ) else a.modelo} "
          f"({dispositivo}). Umbral: {UMBRAL}.")
    print("Aviso: modelo entrenado con un corpus simulado; úselo solo para probar el procedimiento.\n")

    def clasificar(textos: list[str]) -> None:
        preparados = [preparar(lim, t) for t in textos]
        enc = tok(preparados, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt")
        with torch.no_grad():
            prob = torch.softmax(modelo(**enc.to(dispositivo)).logits.float(), -1)[:, 1].cpu().tolist()
        for t, p_txt, p in zip(textos, preparados, prob):
            etiqueta = "CON acoso sexual" if p >= UMBRAL else "SIN acoso sexual"
            print(f"Relato: {t}")
            if p_txt != t:
                print(f"Texto que recibe el modelo: {p_txt}")
            print(f"→ {etiqueta}  (probabilidad de acoso: {p:.3f})\n")

    if a.archivo:
        textos = [l.strip() for l in a.archivo.read_text(encoding="utf-8").splitlines() if l.strip()]
        for i in range(0, len(textos), 32):
            clasificar(textos[i:i + 32])
    elif a.relatos:
        clasificar(a.relatos)
    else:
        print("Escriba un relato y pulse Enter (línea vacía o Ctrl+D para salir).")
        while True:
            try:
                t = input("> ").strip()
            except EOFError:
                break
            if not t:
                break
            clasificar([t])


if __name__ == "__main__":
    main()
