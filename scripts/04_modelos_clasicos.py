#!/usr/bin/env python3
"""
04_modelos_clasicos.py — Modelos de comparación (TF-IDF) y líneas base.

Configuraciones (9 + líneas base):
  regresión logística, SVM lineal y Naïve Bayes multinomial, cada uno
    - sin tratamiento del desbalance,
    - con ponderación de clases (pesos inversos a la frecuencia),
    - con SMOTE (sobremuestreo sintético de la clase positiva, solo en entrenamiento);
  líneas base: mayoritaria, léxica (lista fija) y de longitud (umbral ajustado en entrenamiento).

Procedimiento (Algoritmo 1 de la tesis):
  1. Validación cruzada de 5 pliegues sobre los 50 000 relatos de modelado. En cada pliegue
     el TF-IDF y SMOTE se ajustan SOLO con el entrenamiento del pliegue (sin fuga).
  2. Para cada modelo y tratamiento se elige el hiperparámetro con mayor macro F1 medio.
  3. Se reentrena con los 50 000 relatos y se evalúa UNA vez en la prueba, y además en las
     variantes de prueba sin frases plantilla (robustez).

Paralelización: en la validación cruzada, los 27 entrenamientos de cada pliegue se
reparten entre varios hilos (liblinear libera el GIL). El resultado es el mismo; solo
cambia la columna «segundos» de cv_resultados.csv, que no se usa. El entrenamiento final
se hace de uno en uno, para que los tiempos que se comparan con BETO (costo) no se
vean afectados por la competencia entre hilos.

Uso:  python scripts/04_modelos_clasicos.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun_experimentos import (PART, RES, SEMILLA, ajustar_umbral_longitud, cargar, linea_lexica,  # noqa: E402
                                metricas, resumen_particion)

SALIDA = RES / "clasicos"
MODELOS = {
    "RL": ("C", [0.1, 1.0, 10.0], lambda p, bal: LogisticRegression(C=p, max_iter=3000, solver="liblinear",
                                                                     class_weight="balanced" if bal else None)),
    "SVM": ("C", [0.01, 0.1, 1.0], lambda p, bal: LinearSVC(C=p, class_weight="balanced" if bal else None)),
    "NB": ("alpha", [0.1, 0.5, 1.0], lambda p, bal: MultinomialNB(alpha=p)),
}
TRATAMIENTOS = ["sin_tratamiento", "ponderacion", "smote"]
HILOS = min(8, os.cpu_count() or 1)


def vectorizador():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True, dtype=np.float32)


def entrenar(nombre, param, tratamiento, X, y, X_smote=None, y_smote=None):
    modelo = MODELOS[nombre][2](param, tratamiento == "ponderacion")
    if tratamiento == "smote":
        modelo.fit(X_smote, y_smote)
    elif tratamiento == "ponderacion" and nombre == "NB":      # NB no tiene class_weight
        modelo.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        modelo.fit(X, y)
    return modelo


def puntaje(modelo, X):
    return modelo.decision_function(X) if hasattr(modelo, "decision_function") else modelo.predict_proba(X)[:, 1]


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    rp = resumen_particion()
    lista = rp["lista_lexica"]
    pl = pd.read_csv(PART / "modelado_pliegues.csv")
    part = pd.read_csv(PART / "particion.csv")
    mod = cargar(pl.id_relato).merge(pl[["id_relato", "pliegue"]])
    prueba = cargar(part.loc[part.conjunto == "prueba", "id_relato"])
    robust = pd.read_csv(PART / "prueba_sin_plantillas.csv")
    print(f"Modelado: {len(mod)} | prueba: {len(prueba)} | variantes de robustez: {len(robust)}", flush=True)

    # ------------------------------------------------------------------ CV
    filas = []
    for k in range(5):
        tr, va = mod[mod.pliegue != k], mod[mod.pliegue == k]
        t0 = time.time()
        vec = vectorizador()
        Xtr, Xva = vec.fit_transform(tr.texto_procesado), vec.transform(va.texto_procesado)
        ytr, yva = tr.etiqueta.to_numpy(), va.etiqueta.to_numpy()
        Xsm, ysm = SMOTE(random_state=SEMILLA).fit_resample(Xtr, ytr)
        print(f"Pliegue {k}: TF-IDF {Xtr.shape}, SMOTE {Xsm.shape} ({time.time() - t0:.0f} s)", flush=True)
        def evaluar(tarea):
            nombre, pnom, trat, p = tarea
            t1 = time.time()
            m = entrenar(nombre, p, trat, Xtr, ytr, Xsm, ysm)
            return {"modelo": nombre, "tratamiento": trat, "param": pnom, "valor": p, "pliegue": k,
                    "segundos": time.time() - t1, **metricas(yva, m.predict(Xva))}

        # La regresión logística ordena en el sitio los índices de la matriz dispersa al
        # entrenar (en la versión secuencial lo hacía en el primer entrenamiento del pliegue).
        # Se ordenan aquí, antes de repartir: así ningún hilo modifica una matriz que otro
        # está leyendo, y todos ven la misma matriz que en la versión secuencial.
        Xtr.sort_indices(); Xsm.sort_indices()
        tareas = [(nombre, pnom, trat, p) for nombre, (pnom, valores, _) in MODELOS.items()
                  for trat in TRATAMIENTOS for p in valores]
        with ThreadPoolExecutor(HILOS) as ex:            # map conserva el orden de las tareas
            filas.extend(ex.map(evaluar, tareas))
        umbral = ajustar_umbral_longitud(tr.n_palabras, ytr)
        for nombre, pred in (("Mayoritaria", np.zeros(len(va), dtype=int)),
                             ("Léxica", linea_lexica(va.texto_procesado, lista)),
                             ("Longitud", (va.n_palabras.to_numpy() > umbral).astype(int))):
            filas.append({"modelo": nombre, "tratamiento": "-", "param": "umbral" if nombre == "Longitud" else "-",
                          "valor": umbral if nombre == "Longitud" else np.nan, "pliegue": k, "segundos": 0,
                          **metricas(yva, pred)})
    cv = pd.DataFrame(filas)
    cv.to_csv(SALIDA / "cv_resultados.csv", index=False)

    medias = cv.groupby(["modelo", "tratamiento", "valor"], dropna=False)[["macro_f1", "f1_pos"]].mean().reset_index()
    mejores = (medias[medias.modelo.isin(MODELOS)].sort_values(["macro_f1", "f1_pos"], ascending=False)
               .groupby(["modelo", "tratamiento"]).head(1))
    mejores.to_csv(SALIDA / "mejores_hiperparametros.csv", index=False)
    print(mejores.to_string(index=False), flush=True)

    # ------------------------------------------------- final + prueba única
    t0 = time.time()
    vec = vectorizador()
    X = vec.fit_transform(mod.texto_procesado)
    y = mod.etiqueta.to_numpy()
    Xsm, ysm = SMOTE(random_state=SEMILLA).fit_resample(X, y)
    Xte = vec.transform(prueba.texto_procesado)
    pred = pd.DataFrame({"id_relato": prueba.id_relato, "etiqueta": prueba.etiqueta})
    pred_rob = robust[["id_relato", "variante"]].copy()
    Xrob = vec.transform(robust.texto_procesado)
    tiempos = {"vectorizacion_s": time.time() - t0, "n_caracteristicas": X.shape[1]}
    for r in mejores.itertuples():
        nombre_cfg = f"{r.modelo}_{r.tratamiento}"
        t1 = time.time()
        m = entrenar(r.modelo, r.valor, r.tratamiento, X, y, Xsm, ysm)
        t2 = time.time()
        pred[f"{nombre_cfg}_pred"] = m.predict(Xte)
        pred[f"{nombre_cfg}_puntaje"] = puntaje(m, Xte)
        t3 = time.time()
        pred_rob[f"{nombre_cfg}_pred"] = m.predict(Xrob)
        tiempos[nombre_cfg] = {"entrenamiento_s": t2 - t1, "prediccion_prueba_s": t3 - t2, "hiperparametro": r.valor}
        print(f"{nombre_cfg}: {metricas(prueba.etiqueta, pred[f'{nombre_cfg}_pred'])}", flush=True)

    umbral = ajustar_umbral_longitud(mod.n_palabras, y)
    pred["Mayoritaria_pred"] = 0
    pred["Lexica_pred"] = linea_lexica(prueba.texto_procesado, lista)
    pred["Longitud_pred"] = (prueba.n_palabras.to_numpy() > umbral).astype(int)
    pred_rob["Lexica_pred"] = linea_lexica(robust.texto_procesado, lista)
    n_rob = (robust.texto.str.split().str.len()).to_numpy()
    pred_rob["Longitud_pred"] = (n_rob > umbral).astype(int)
    pred_rob["n_palabras"] = n_rob
    pred.to_csv(SALIDA / "predicciones_prueba.csv.gz", index=False)
    pred_rob.to_csv(SALIDA / "predicciones_robustez.csv.gz", index=False)
    tiempos["umbral_longitud"] = int(umbral)
    (SALIDA / "tiempos_y_parametros.json").write_text(json.dumps(tiempos, indent=2, default=float), encoding="utf-8")
    print("Listo:", SALIDA)


if __name__ == "__main__":
    main()
