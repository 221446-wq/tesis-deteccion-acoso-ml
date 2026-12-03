#!/usr/bin/env python3
"""
03_particion.py — Partición de los datos y definiciones previas al entrenamiento.

1. Divide el corpus final en DESARROLLO (80 %) y PRUEBA (20 %), estratificado por clase.
   Cada relato corresponde a un participante distinto y los casi duplicados ya se
   eliminaron en la limpieza, de modo que la división por relato equivale a la división
   por participante que exige la tesis. La PRUEBA no se vuelve a tocar hasta la
   evaluación final.
2. Del desarrollo toma una muestra estratificada de N_MODELADO relatos, la MISMA para
   todos los modelos, y la reparte en 5 pliegues estratificados para la validación
   cruzada.
3. Fija, ANTES de entrenar y solo con datos de desarrollo:
   - la lista de términos de la línea base léxica;
   - las frases plantilla asociadas a una clase (para la prueba de robustez).

Uso:  python scripts/03_particion.py
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

SEMILLA = 42
PCT_PRUEBA = 0.20
N_MODELADO = 50_000
N_PLIEGUES = 5

RAIZ = Path(__file__).resolve().parent.parent
FINAL = RAIZ / "corpus" / "limpio" / "corpus_final.csv"
SALIDA = RAIZ / "corpus" / "particiones"

# Lista de la línea base léxica (términos sexuales explícitos, en forma lematizada y sin
# tildes, igual que `texto_procesado`). Se fija aquí, antes de entrenar ningún modelo.
LISTA_LEXICA = ["acoso", "acosar", "acosador", "hostigamiento", "hostigar", "sexual", "sexo", "tocar",
                "toqueteo", "manosear", "besar", "beso", "nalga", "seno", "pecho", "pierna", "intimo",
                "intima", "desnudo", "pack", "nude", "violar", "violacion", "abusar", "abuso", "excitar",
                "cuerpo"]


def frases(t: str) -> set[str]:
    return {re.sub(r"\s+", " ", f).strip(" ,") for f in re.split(r"[.!?\n]+", t.lower()) if len(f.split()) >= 4}


def main() -> None:
    t0 = time.time()
    SALIDA.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FINAL, usecols=["id_relato", "etiqueta"])

    dev, prueba = train_test_split(df, test_size=PCT_PRUEBA, stratify=df.etiqueta, random_state=SEMILLA)
    modelado, _ = train_test_split(dev, train_size=N_MODELADO, stratify=dev.etiqueta, random_state=SEMILLA)
    modelado = modelado.sort_values("id_relato").reset_index(drop=True)
    modelado["pliegue"] = -1
    for k, (_, va) in enumerate(StratifiedKFold(N_PLIEGUES, shuffle=True, random_state=SEMILLA)
                                .split(modelado, modelado.etiqueta)):
        modelado.loc[va, "pliegue"] = k

    particion = pd.concat([dev.assign(conjunto="desarrollo"), prueba.assign(conjunto="prueba")])
    particion["modelado"] = particion.id_relato.isin(modelado.id_relato)
    particion.sort_values("id_relato").to_csv(SALIDA / "particion.csv", index=False)
    modelado.to_csv(SALIDA / "modelado_pliegues.csv", index=False)
    assert not set(dev.id_relato) & set(prueba.id_relato)

    # Frases plantilla: solo con los relatos de modelado (nunca con la prueba)
    txt = pd.read_csv(FINAL, usecols=["id_relato", "texto"])
    txt = txt[txt.id_relato.isin(modelado.id_relato)].merge(modelado[["id_relato", "etiqueta"]])
    conteo = {0: Counter(), 1: Counter()}
    for t, e in zip(txt.texto, txt.etiqueta):
        conteo[e].update(frases(t))
    n0, n1 = (txt.etiqueta == 0).sum(), (txt.etiqueta == 1).sum()
    fr = pd.DataFrame({"pct_0": pd.Series(conteo[0]) / n0 * 100, "pct_1": pd.Series(conteo[1]) / n1 * 100}).fillna(0)
    fr["pct_total"] = (fr.pct_0 * n0 + fr.pct_1 * n1) / (n0 + n1)
    fr["razon_0_1"] = (fr.pct_0 + 0.01) / (fr.pct_1 + 0.01)
    plantillas = fr[(fr.pct_total >= 1) & ((fr.razon_0_1 >= 5) | (fr.razon_0_1 <= 0.2))].sort_values("razon_0_1", ascending=False)
    plantillas.round(3).rename_axis("frase").to_csv(SALIDA / "frases_plantilla.csv")

    resumen = {
        "semilla": SEMILLA, "corpus": len(df),
        "desarrollo": len(dev), "prueba": len(prueba), "modelado": len(modelado), "pliegues": N_PLIEGUES,
        "pct_positivos": {"corpus": round(100 * df.etiqueta.mean(), 2), "desarrollo": round(100 * dev.etiqueta.mean(), 2),
                          "prueba": round(100 * prueba.etiqueta.mean(), 2), "modelado": round(100 * modelado.etiqueta.mean(), 2)},
        "relatos_por_pliegue": modelado.pliegue.value_counts().sort_index().tolist(),
        "lista_lexica": LISTA_LEXICA,
        "frases_plantilla": {"clase_0": plantillas.index[plantillas.razon_0_1 >= 5].tolist(),
                             "clase_1": plantillas.index[plantillas.razon_0_1 <= 0.2].tolist()},
        "segundos": round(time.time() - t0, 1),
    }
    (SALIDA / "particion_resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in resumen.items() if k not in ("lista_lexica",)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
