#!/usr/bin/env python3
"""
05_beto.py — Ajuste fino de BETO para la clasificación binaria de acoso sexual.

Modelo: dccuchile/bert-base-spanish-wwm-cased (BETO), con una cabeza de clasificación
binaria sobre el token [CLS]. Entrada: la columna `texto` (anonimizada, sin quitar
palabras vacías ni tildes).

Configuraciones (tratamiento del desbalance):
  - sin_tratamiento: entropía cruzada estándar;
  - ponderacion:     entropía cruzada con pesos inversos a la frecuencia de cada clase.

Procedimiento (Algoritmo 1 de la tesis):
  1. Validación cruzada de 5 pliegues sobre los 50 000 relatos de modelado (los mismos
     pliegues que los modelos clásicos).
  2. m* = configuración con mayor macro F1 medio (desempate: F1 de la clase positiva).
  3. Cada configuración se reentrena con los 50 000 relatos y se evalúa UNA vez en la
     prueba, en las variantes sin frases plantilla y en una muestra de relatos ambiguos.

Hiperparámetros fijos (recomendados para BERT-base): lr 2e-5, 2 épocas, lote efectivo 16
(8 x 2 de acumulación), calentamiento 10 %, decaimiento 0,01, max_length 256.
Se usa precisión mixta (FP16) solo en GPU con capacidad >= 7.0; en GPU anteriores
(p. ej. Quadro P2000) se entrena en FP32.

El script se puede reanudar: cada pliegue y cada modelo final guarda su resultado.
Uso:  python scripts/05_beto.py [--benchmark]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun_experimentos import PART, RAIZ, RES, SEMILLA, cargar, metricas  # noqa: E402

MODELO = "dccuchile/bert-base-spanish-wwm-cased"
SALIDA = RES / "beto"
DIR_MODELOS = RAIZ / "modelos"
CONFIGS = ["sin_tratamiento", "ponderacion"]
HP = {"lr": 2e-5, "epocas": 2, "micro_lote": 8, "acumulacion": 2, "calentamiento": 0.1,
      "decaimiento": 0.01, "max_length": 256, "lote_inferencia": 64}
N_AMBIGUOS = 5000


def fijar_semilla(s=SEMILLA):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def tokenizar(tok, textos, bloque=20_000):
    ids = []
    for i in range(0, len(textos), bloque):
        enc = tok(list(textos[i:i + bloque]), truncation=True, max_length=HP["max_length"])["input_ids"]
        ids.extend(np.asarray(e, dtype=np.int32) for e in enc)
    return ids


def lotes(ids, tam, barajar, rng=None):
    """Índices de lotes agrupados por longitud (menos relleno); orden aleatorio si `barajar`."""
    orden = np.arange(len(ids))
    if barajar:
        rng.shuffle(orden)
        trozos = [orden[i:i + tam * 50] for i in range(0, len(orden), tam * 50)]
        orden = np.concatenate([t[np.argsort([len(ids[j]) for j in t])] for t in trozos])
        grupos = [orden[i:i + tam] for i in range(0, len(orden), tam)]
        rng.shuffle(grupos)
        return grupos
    orden = orden[np.argsort([len(x) for x in ids])]
    return [orden[i:i + tam] for i in range(0, len(orden), tam)]


def colacionar(ids, idx, pad, dispositivo):
    largo = max(len(ids[i]) for i in idx)
    x = np.full((len(idx), largo), pad, dtype=np.int64)
    for f, i in enumerate(idx):
        x[f, :len(ids[i])] = ids[i]
    x = torch.from_numpy(x).to(dispositivo)
    return x, (x != pad).long()


def entrenar(ids, y, config, dispositivo, usar_fp16, pad, registro, max_pasos=None):
    fijar_semilla()
    modelo = AutoModelForSequenceClassification.from_pretrained(MODELO, num_labels=2).to(dispositivo)
    pesos = None
    if config == "ponderacion":
        frec = np.bincount(y, minlength=2)
        pesos = torch.tensor(len(y) / (2 * frec), dtype=torch.float32, device=dispositivo)
    rng = np.random.default_rng(SEMILLA)
    pasos_epoca = math.ceil(len(ids) / HP["micro_lote"] / HP["acumulacion"])
    total = pasos_epoca * HP["epocas"] if max_pasos is None else max_pasos
    sin_decay = ["bias", "LayerNorm.weight"]
    grupos = [{"params": [p for n, p in modelo.named_parameters() if not any(s in n for s in sin_decay)],
               "weight_decay": HP["decaimiento"]},
              {"params": [p for n, p in modelo.named_parameters() if any(s in n for s in sin_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(grupos, lr=HP["lr"])
    sched = get_linear_schedule_with_warmup(opt, int(HP["calentamiento"] * total), total)
    escalador = torch.amp.GradScaler("cuda", enabled=usar_fp16)
    yt = torch.tensor(y, dtype=torch.long)
    paso, t0 = 0, time.time()
    modelo.train()
    for ep in range(HP["epocas"]):
        perdida_acum, n_lotes = 0.0, 0
        for b, idx in enumerate(lotes(ids, HP["micro_lote"], True, rng)):
            x, m = colacionar(ids, idx, pad, dispositivo)
            with torch.autocast("cuda", dtype=torch.float16, enabled=usar_fp16):
                logits = modelo(input_ids=x, attention_mask=m).logits
            perdida = cross_entropy(logits.float(), yt[idx].to(dispositivo), weight=pesos) / HP["acumulacion"]
            escalador.scale(perdida).backward()
            perdida_acum += perdida.item() * HP["acumulacion"]; n_lotes += 1
            if (b + 1) % HP["acumulacion"] == 0:
                escalador.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
                escalador.step(opt); escalador.update(); opt.zero_grad(set_to_none=True); sched.step()
                paso += 1
                if paso % 500 == 0:
                    registro(f"    paso {paso}/{total} | pérdida media {perdida_acum / n_lotes:.4f} | "
                             f"{time.time() - t0:.0f} s")
                if max_pasos is not None and paso >= max_pasos:
                    return modelo, time.time() - t0
        registro(f"    época {ep + 1} terminada | pérdida media {perdida_acum / max(1, n_lotes):.4f} | {time.time() - t0:.0f} s")
    return modelo, time.time() - t0


@torch.no_grad()
def predecir(modelo, ids, dispositivo, usar_fp16, pad):
    modelo.eval()
    prob = np.zeros(len(ids), dtype=np.float32)
    for idx in lotes(ids, HP["lote_inferencia"], False):
        x, m = colacionar(ids, idx, pad, dispositivo)
        with torch.autocast("cuda", dtype=torch.float16, enabled=usar_fp16):
            logits = modelo(input_ids=x, attention_mask=m).logits
        prob[idx] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
    modelo.train()
    return prob


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true", help="Solo mide la velocidad (200 pasos)")
    args = ap.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "cv").mkdir(exist_ok=True)
    log_lineas = []

    def registro(msg):
        linea = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(linea, flush=True); log_lineas.append(linea)
        with (SALIDA / "log_beto.txt").open("a", encoding="utf-8") as f:
            f.write(linea + "\n")

    dispositivo = "cuda"
    cap = torch.cuda.get_device_capability(0)
    usar_fp16 = cap >= (7, 0)
    entorno = {"gpu": torch.cuda.get_device_name(0), "capacidad": cap, "fp16": usar_fp16,
               "torch": torch.__version__, "modelo": MODELO, **HP}
    registro(f"Entorno: {entorno}")
    tok = AutoTokenizer.from_pretrained(MODELO)
    pad = tok.pad_token_id

    pl = pd.read_csv(PART / "modelado_pliegues.csv")
    mod = cargar(pl.id_relato, ("id_relato", "texto", "etiqueta")).merge(pl[["id_relato", "pliegue"]])
    ids_mod = tokenizar(tok, mod.texto.tolist())
    y = mod.etiqueta.to_numpy()
    largos = np.array([len(x) for x in ids_mod])
    registro(f"Modelado tokenizado: {len(ids_mod)} relatos | subpalabras mediana {np.median(largos):.0f}, "
             f"p99 {np.percentile(largos, 99):.0f}, truncados a {HP['max_length']}: {(largos >= HP['max_length']).sum()}")

    if args.benchmark:
        _, seg = entrenar(ids_mod[:20_000], y[:20_000], "sin_tratamiento", dispositivo, usar_fp16, pad, registro, max_pasos=200)
        registro(f"BENCHMARK: 200 pasos ({200 * 16} relatos) en {seg:.0f} s → {200 * 16 / seg:.1f} relatos/s; "
                 f"memoria GPU máx. {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
        return

    # ------------------------------------------------------------------ CV
    for config in CONFIGS:
        for k in range(5):
            archivo = SALIDA / "cv" / f"{config}_pliegue{k}.json"
            if archivo.exists():
                continue
            registro(f"CV {config} · pliegue {k}")
            tr, va = np.flatnonzero(mod.pliegue != k), np.flatnonzero(mod.pliegue == k)
            modelo, seg = entrenar([ids_mod[i] for i in tr], y[tr], config, dispositivo, usar_fp16, pad, registro)
            prob = predecir(modelo, [ids_mod[i] for i in va], dispositivo, usar_fp16, pad)
            res = {"config": config, "pliegue": k, "segundos_entrenamiento": seg,
                   **metricas(y[va], (prob >= 0.5).astype(int))}
            archivo.write_text(json.dumps(res, indent=2), encoding="utf-8")
            registro(f"  → macro F1 = {res['macro_f1']:.4f} | exhaustividad = {res['exhaustividad']:.4f}")
            del modelo; torch.cuda.empty_cache()
    cv = pd.DataFrame([json.loads(p.read_text()) for p in sorted((SALIDA / "cv").glob("*.json"))])
    cv.to_csv(SALIDA / "cv_resultados.csv", index=False)
    medias = cv.groupby("config")[["macro_f1", "f1_pos"]].mean().sort_values(["macro_f1", "f1_pos"], ascending=False)
    m_estrella = medias.index[0]
    registro(f"Medias CV:\n{medias.round(4)}\nm* = BETO_{m_estrella}")

    # ------------------------------------------- final + prueba única
    part = pd.read_csv(PART / "particion.csv")
    prueba = cargar(part.loc[part.conjunto == "prueba", "id_relato"], ("id_relato", "texto", "etiqueta"))
    robust = pd.read_csv(PART / "prueba_sin_plantillas.csv")
    amb = pd.read_csv(RAIZ / "corpus" / "limpio" / "ambiguos.csv").sample(N_AMBIGUOS, random_state=SEMILLA)
    ids_te, ids_rob, ids_amb = (tokenizar(tok, d.texto.tolist()) for d in (prueba, robust, amb))
    for config in CONFIGS:
        archivo = SALIDA / f"predicciones_{config}.npz"
        if archivo.exists():
            continue
        registro(f"FINAL {config}: entrenamiento con {len(ids_mod)} relatos")
        modelo, seg = entrenar(ids_mod, y, config, dispositivo, usar_fp16, pad, registro)
        t0 = time.time()
        p_te = predecir(modelo, ids_te, dispositivo, usar_fp16, pad)
        seg_pred = time.time() - t0
        p_rob = predecir(modelo, ids_rob, dispositivo, usar_fp16, pad)
        p_amb = predecir(modelo, ids_amb, dispositivo, usar_fp16, pad)
        np.savez_compressed(archivo, prueba=p_te, robustez=p_rob, ambiguos=p_amb,
                            segundos_entrenamiento=seg, segundos_prediccion_prueba=seg_pred)
        registro(f"  prueba: {metricas(prueba.etiqueta, (p_te >= 0.5).astype(int))} | "
                 f"entrenamiento {seg:.0f} s, predicción {seg_pred:.0f} s")
        modelo.save_pretrained(DIR_MODELOS / f"beto_{config}"); tok.save_pretrained(DIR_MODELOS / f"beto_{config}")
        del modelo; torch.cuda.empty_cache()

    pd.DataFrame({"id_relato": prueba.id_relato}).to_csv(SALIDA / "ids_prueba.csv", index=False)
    robust[["id_relato", "variante"]].to_csv(SALIDA / "ids_robustez.csv", index=False)
    amb[["id_relato", "texto"]].to_csv(SALIDA / "muestra_ambiguos.csv", index=False)
    (SALIDA / "entorno.json").write_text(json.dumps({**entorno, "m_estrella": f"BETO_{m_estrella}"}, indent=2,
                                                     default=str), encoding="utf-8")
    registro("Listo.")


if __name__ == "__main__":
    main()
