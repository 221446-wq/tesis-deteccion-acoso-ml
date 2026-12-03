"""Funciones compartidas por los scripts de experimentación y el cuaderno de resultados."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

RAIZ = Path(__file__).resolve().parent.parent
FINAL = RAIZ / "corpus" / "limpio" / "corpus_final.csv"
PART = RAIZ / "corpus" / "particiones"
RES = RAIZ / "resultados" / "03_experimentos"
SEMILLA = 42


def metricas(y, pred) -> dict:
    """Precisión, exhaustividad y F1 de la clase positiva (acoso), y macro F1."""
    y, pred = np.asarray(y), np.asarray(pred)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "exhaustividad": recall_score(y, pred, zero_division=0),
        "f1_pos": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "exactitud": float((y == pred).mean()),
    }


def resumen_particion() -> dict:
    return json.loads((PART / "particion_resumen.json").read_text(encoding="utf-8"))


def linea_lexica(textos_procesados: pd.Series, lista: list[str]) -> np.ndarray:
    """1 si el relato (procesado) contiene al menos un término de la lista."""
    lista = set(lista)
    return np.array([int(bool(lista & set(t.split()))) for t in textos_procesados], dtype=np.int8)


def ajustar_umbral_longitud(n_palabras, y) -> int:
    """Umbral k que maximiza el macro F1 de la regla 'más de k palabras -> acoso'."""
    n_palabras, y = np.asarray(n_palabras), np.asarray(y)
    mejores = [(f1_score(y, (n_palabras > k).astype(int), average="macro"), k) for k in range(20, 120)]
    return max(mejores)[1]


def cargar(ids=None, columnas=("id_relato", "texto", "texto_procesado", "n_palabras", "etiqueta")) -> pd.DataFrame:
    df = pd.read_csv(FINAL, usecols=list(columnas))
    if ids is not None:
        df = df[df.id_relato.isin(set(ids))]
    return df.reset_index(drop=True)
