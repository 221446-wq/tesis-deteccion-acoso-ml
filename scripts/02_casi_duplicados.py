#!/usr/bin/env python3
"""
02_casi_duplicados.py — Fase 1 (continuación): eliminación de relatos casi duplicados.

El paso 01 elimina los duplicados EXACTOS (tras anonimizar y normalizar). Quedan
variantes casi idénticas de un mismo relato: otra fórmula de saludo, todo en
MAYÚSCULAS, una letra cambiada. Si una variante queda en el entrenamiento y otra en
la prueba, el modelo "reconoce" el relato y las métricas se inflan (fuga de
información). Este paso las detecta y conserva una sola versión de cada relato.

Método
  1. Representación: TF-IDF de unigramas y bigramas de `texto_procesado`
     (HashingVectorizer + TfidfTransformer, para no guardar el vocabulario en memoria).
  2. Candidatos: MinHash (63 permutaciones) sobre el conjunto de PALABRAS de cada relato
     + LSH (21 bandas de 3 filas). Solo los relatos que coinciden en alguna banda se
     comparan. Se usan palabras sueltas porque un error de tipeo cambia dos bigramas
     pero solo una palabra. El proceso se repite en varias pasadas (con permutaciones
     nuevas) sobre los relatos que siguen conservados, hasta que casi no aparecen
     pares nuevos. Dentro de cada grupo de LSH de hasta 40 relatos se comparan todos los
     pares; en los grupos mayores, cada relato con el primero y con el anterior.
  3. Verificación: similitud coseno exacta entre los candidatos; se acepta >= 0,85,
     el umbral de casi duplicado fijado en la tesis.
  4. Decisión: se recorre el corpus en orden de llegada; si un relato es casi igual a
     otro anterior que se conserva, se elimina y se registra de cuál es copia. Si las
     etiquetas no coinciden, se eliminan los dos (etiqueta contradictoria).
  5. Validación: en una muestra aleatoria se buscan casi duplicados por fuerza bruta,
     antes y después, para medir cuántos escapan al método.

Requisitos: numpy, scipy, scikit-learn (ver requirements.txt). Python >= 3.10.

Uso:
    python scripts/02_casi_duplicados.py \
        --entrada corpus/limpio/corpus_limpio.csv \
        --salida corpus/limpio/corpus_final.csv \
        --resultados resultados/01_limpieza
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

UMBRAL = 0.85
N_PERM, FILAS_BANDA = 63, 3          # 21 bandas de 3 filas
PRIMO = (1 << 31) - 1
SEMILLA = 42
N_VALIDACION = 20_000
MAX_PASADAS = 12
MIN_NUEVOS = 0.0005         # se detiene si una pasada elimina < 0,05 % de los relatos

csv.field_size_limit(sys.maxsize)

# Hilos para los cálculos por bloques. NumPy y SciPy liberan el GIL en estas
# operaciones, así que varios hilos trabajan a la vez sin copiar las matrices
# (con procesos, cada uno necesitaría su copia y el equipo tiene poca RAM).
HILOS = min(8, os.cpu_count() or 1)


def en_hilos(funcion, elementos):
    """map() repartido entre HILOS hilos; devuelve los resultados en orden."""
    if HILOS <= 1:
        return list(map(funcion, elementos))
    with ThreadPoolExecutor(HILOS) as ex:
        return list(ex.map(funcion, elementos))


def log(msg: str, registro: list[str]) -> None:
    linea = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(linea, flush=True)
    registro.append(linea)


def vectorizar(textos: pd.Series):
    hv = HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 22, alternate_sign=False,
                           norm=None, dtype=np.float32, token_pattern=r"(?u)\b\w\w+\b")
    X = TfidfTransformer(sublinear_tf=True).fit_transform(hv.transform(textos))
    return X.astype(np.float32).tocsr()


def conjuntos_palabras(textos: pd.Series):
    hv = HashingVectorizer(ngram_range=(1, 1), n_features=2 ** 22, alternate_sign=False, binary=True,
                           norm=None, dtype=np.float32, token_pattern=r"(?u)\b\w\w+\b")
    return hv.transform(textos).tocsr()


def firmas_minhash(X, rng, bloque=100_000) -> np.ndarray:
    a = rng.integers(1, PRIMO, size=N_PERM, dtype=np.int64)
    b = rng.integers(0, PRIMO, size=N_PERM, dtype=np.int64)
    n = X.shape[0]
    firmas = np.empty((n, N_PERM), dtype=np.uint32)

    def bloque_firmas(ini):                 # cada hilo escribe filas distintas
        S = X[ini:ini + bloque]
        idx = S.indices.astype(np.int64)
        inicio = S.indptr[:-1]
        for k in range(N_PERM):
            h = (a[k] * idx + b[k]) % PRIMO
            firmas[ini:ini + S.shape[0], k] = np.minimum.reduceat(h, inicio)

    en_hilos(bloque_firmas, range(0, n, bloque))
    return firmas


def candidatos_lsh(firmas: np.ndarray, todos_contra_todos: int = 40) -> np.ndarray:
    """Pares (i, j), i < j, que coinciden en al menos una banda. En los grupos de
    coincidencia de hasta `todos_contra_todos` relatos se comparan todos los pares; en
    los más grandes, cada relato con el primero y con el anterior del grupo."""
    n = firmas.shape[0]
    pares = []
    for banda in range(N_PERM // FILAS_BANDA):
        f = firmas[:, banda * FILAS_BANDA:(banda + 1) * FILAS_BANDA].astype(np.uint64)
        clave = f[:, 0] * np.uint64(0x9E3779B97F4A7C15) ^ f[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F) ^ f[:, 2]
        orden = np.argsort(clave, kind="stable")
        cs = clave[orden]
        inicios = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
        tam = np.diff(np.r_[inicios, n])
        # grupos pequeños: todos contra todos
        for t in range(2, todos_contra_todos + 1):
            ini_t = inicios[tam == t]
            if len(ini_t) == 0:
                continue
            M = orden[ini_t[:, None] + np.arange(t)]
            a_, b_ = np.triu_indices(t, 1)
            i, j = np.minimum(M[:, a_], M[:, b_]).ravel(), np.maximum(M[:, a_], M[:, b_]).ravel()
            pares.append(i.astype(np.int64) * n + j)
        # grupos grandes: con el primero y con el anterior
        for ini_g, t in zip(inicios[tam > todos_contra_todos], tam[tam > todos_contra_todos]):
            M = orden[ini_g:ini_g + t]
            for otro, actual in ((np.full(t - 1, M[0]), M[1:]), (M[:-1], M[1:])):
                i, j = np.minimum(otro, actual), np.maximum(otro, actual)
                pares.append(i.astype(np.int64) * n + j)
    codigo = np.concatenate(pares)          # igual que np.unique, pero más rápido
    codigo.sort()
    codigo = codigo[np.r_[True, codigo[1:] != codigo[:-1]]]
    return np.stack([codigo // n, codigo % n], axis=1)


def coseno_pares(X, pares: np.ndarray, bloque=200_000) -> np.ndarray:
    sim = np.empty(len(pares), dtype=np.float32)

    def bloque_coseno(ini):
        p = pares[ini:ini + bloque]
        sim[ini:ini + len(p)] = np.asarray(X[p[:, 0]].multiply(X[p[:, 1]]).sum(1)).ravel()

    en_hilos(bloque_coseno, range(0, len(pares), bloque))
    return sim


def vecino_mas_cercano(X, filas: np.ndarray, bloque=1000):
    """Fuerza bruta: similitud y posición del vecino más parecido dentro de `filas`."""
    Xs = X[filas]
    XsT = Xs.T.tocsr()
    mejor = np.zeros(len(filas), dtype=np.float32)

    def bloque_vecino(ini):
        B = (Xs[ini:ini + bloque] @ XsT).toarray()
        B[np.arange(B.shape[0]), np.arange(ini, ini + B.shape[0])] = 0
        mejor[ini:ini + bloque] = B.max(1)

    en_hilos(bloque_vecino, range(0, len(filas), bloque))
    return mejor


def tabla_embudo(emb: pd.DataFrame, ruta: Path) -> None:
    """Tabla LaTeX del embudo completo de limpieza (pasos 01 y 02)."""
    fmt = lambda v: f"{v:,}".replace(",", "\\,") if v >= 10000 else str(v)
    filas = [f"{e} & {'--' if i == 0 else fmt(int(k))} & {fmt(int(r))} \\\\"
             for i, (e, k, r) in enumerate(zip(emb.etapa, emb.eliminados, emb.restantes))]
    total = int(emb.restantes.iloc[-1])
    tex = ["\\begin{table}[H]", "\\begin{threeparttable}", "\\caption{Resumen de la Limpieza}", "\\label{tab:embudo}",
           "\\renewcommand{\\arraystretch}{1.2}", "\\begin{tabular}{@{}L{7.5cm} r r@{}}", "\\toprule",
           "\\textbf{Etapa} & \\textbf{Eliminados} & \\textbf{Registros restantes} \\\\", "\\midrule", *filas,
           "\\midrule", f"\\textbf{{Corpus final}} & & \\textbf{{{fmt(total)}}} \\\\", "\\bottomrule", "\\end{tabular}",
           "\\begin{tablenotes}", "\\item \\textit{Nota.} Las dos últimas etapas corresponden a la eliminación de casi "
           "duplicados (coseno $\\geq$ 0{,}85). Elaboración propia.", "\\end{tablenotes}", "\\end{threeparttable}",
           "\\end{table}", ""]
    ruta.write_text("\n".join(tex), encoding="utf-8")


def main() -> None:
    global HILOS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", default="corpus/limpio/corpus_limpio.csv")
    ap.add_argument("--salida", default="corpus/limpio/corpus_final.csv")
    ap.add_argument("--resultados", default="resultados/01_limpieza")
    ap.add_argument("--hilos", type=int, default=HILOS, help="hilos para los cálculos por bloques (1 = sin paralelizar)")
    args = ap.parse_args()
    HILOS = max(1, args.hilos)
    res = Path(args.resultados)
    (res / "tablas").mkdir(parents=True, exist_ok=True)
    (res / "figuras_datos").mkdir(parents=True, exist_ok=True)
    registro: list[str] = []
    t0 = time.time()
    rng = np.random.default_rng(SEMILLA)

    df = pd.read_csv(args.entrada, usecols=["id_relato", "texto_procesado", "etiqueta"],
                     dtype={"etiqueta": np.int8})
    n = len(df)
    log(f"Entrada: {args.entrada} ({n} relatos)", registro)

    X = vectorizar(df.texto_procesado)
    log(f"TF-IDF: {X.shape[0]} x {X.shape[1]} (no nulos: {X.nnz})", registro)

    # Validación ANTES: casi duplicados en una muestra aleatoria, por fuerza bruta
    muestra_antes = np.sort(rng.choice(n, size=min(N_VALIDACION, n), replace=False))
    nn_antes = vecino_mas_cercano(X, muestra_antes)
    log(f"Validación antes: {(nn_antes >= UMBRAL).mean() * 100:.2f} % de una muestra de "
        f"{len(muestra_antes)} tiene un casi duplicado dentro de la muestra", registro)

    W = conjuntos_palabras(df.texto_procesado)
    etiqueta = df.etiqueta.to_numpy()
    eliminado = np.zeros(n, dtype=bool)
    copia_de = np.full(n, -1, dtype=np.int64)
    sim_con = np.zeros(n, dtype=np.float32)
    conflicto = np.zeros(n, dtype=bool)
    total_cand = total_verif = 0
    todas_sim = []
    pasadas = []
    for pasada in range(1, MAX_PASADAS + 1):
        vivos = np.flatnonzero(~eliminado)
        firmas = firmas_minhash(W[vivos], rng)
        pares_loc = candidatos_lsh(firmas)
        del firmas
        pares = vivos[pares_loc]                      # índices globales; i < j se mantiene
        sim = coseno_pares(X, pares)
        ok = sim >= UMBRAL
        total_cand += len(pares)
        pares, sim = pares[ok], sim[ok]
        total_verif += len(pares)
        todas_sim.append(sim)
        orden = np.lexsort((pares[:, 1], pares[:, 0]))
        nuevos = 0
        # Decisión en orden de llegada: si j es casi igual a un relato anterior i que
        # sigue conservado, j se elimina como copia de i.
        for (i, j), sv in zip(pares[orden], sim[orden]):
            if eliminado[i] or eliminado[j]:
                continue
            eliminado[j] = True
            copia_de[j] = i
            sim_con[j] = sv
            nuevos += 1
            if etiqueta[i] != etiqueta[j]:
                conflicto[i] = conflicto[j] = True
        pasadas.append({"pasada": pasada, "candidatos": int(len(ok)), "verificados": int(len(pares)),
                        "eliminados": nuevos})
        log(f"Pasada {pasada}: {len(ok)} candidatos, {len(pares)} verificados, {nuevos} eliminados", registro)
        if nuevos < MIN_NUEVOS * n:
            break
    sim = np.concatenate(todas_sim)
    n_copias = np.bincount(copia_de[copia_de >= 0], minlength=n)
    motivo = np.where(conflicto, "casi_duplicado_contradictorio", np.where(eliminado, "casi_duplicado", ""))
    quitar = eliminado | conflicto
    log(f"Eliminados por casi duplicado: {int((eliminado & ~conflicto).sum())}; "
        f"por etiqueta contradictoria: {int(conflicto.sum())}; conservados: {int((~quitar).sum())}", registro)

    # Validación DESPUÉS: misma prueba sobre una muestra del corpus resultante
    conservados = np.flatnonzero(~quitar)
    muestra_desp = np.sort(rng.choice(conservados, size=min(N_VALIDACION, len(conservados)), replace=False))
    nn_desp = vecino_mas_cercano(X, muestra_desp)
    log(f"Validación después: {(nn_desp >= UMBRAL).mean() * 100:.2f} % de una muestra de "
        f"{len(muestra_desp)} tiene un casi duplicado dentro de la muestra", registro)

    # ---- Archivos ----------------------------------------------------------
    ids = df.id_relato.to_numpy()
    descartes = pd.DataFrame({"id_relato": ids[quitar], "motivo": motivo[quitar],
                              "copia_de": np.where(copia_de[quitar] >= 0, ids[np.maximum(copia_de[quitar], 0)], ""),
                              "similitud": np.round(sim_con[quitar], 3)})
    ruta_desc = Path(args.entrada).with_name("descartes_casi_duplicados.csv")
    descartes.to_csv(ruta_desc, index=False)

    variantes = pd.Series(n_copias, index=ids)
    with open(args.entrada, encoding="utf-8", newline="") as fi, \
            open(args.salida, "w", encoding="utf-8", newline="") as fo:
        lec, esc = csv.reader(fi), csv.writer(fo)
        cab = next(lec)
        esc.writerow(cab + ["n_variantes_eliminadas"])
        conservar = set(ids[~quitar])
        for fila in lec:
            if fila[0] in conservar:
                esc.writerow(fila + [int(variantes[fila[0]])])

    clases_final = Counter(etiqueta[~quitar].tolist())
    tam_grupo = Counter((n_copias[(~quitar) & (n_copias > 0)] + 1).tolist())
    hist_sim = np.histogram(sim, bins=np.arange(UMBRAL, 1.0001, 0.005))
    pd.DataFrame({"similitud": np.round(hist_sim[1][:-1], 3), "pares": hist_sim[0]}).to_csv(
        res / "figuras_datos" / "similitud_casi_duplicados.csv", index=False)
    pd.DataFrame(sorted(tam_grupo.items()), columns=["tamano_grupo", "relatos_conservados"]).to_csv(
        res / "casi_duplicados_tamano_grupo.csv", index=False)
    pd.DataFrame({"momento": "antes", "similitud_vecino": nn_antes}).pipe(
        lambda a: pd.concat([a, pd.DataFrame({"momento": "despues", "similitud_vecino": nn_desp})])).to_csv(
        res / "figuras_datos" / "validacion_vecino.csv", index=False)

    emb = pd.read_csv(res / "embudo_limpieza.csv")
    k1, k2 = int((eliminado & ~conflicto).sum()), int(conflicto.sum())
    ult = int(emb.restantes.iloc[-1])
    emb = pd.concat([emb, pd.DataFrame([
        {"etapa": "Relatos casi duplicados", "eliminados": k1, "restantes": ult - k1},
        {"etapa": "Casi duplicados contradictorios", "eliminados": k2, "restantes": ult - k1 - k2}])],
        ignore_index=True)
    emb.to_csv(res / "embudo_final.csv", index=False)
    tabla_embudo(emb, res / "tablas" / "tab_embudo_final.tex")
    fmt = lambda v: (f"{v:,}".replace(",", "\\thinspace ") if v >= 10000 else str(v))
    emb.assign(x=range(len(emb)), rotulo=[fmt(r) if i == 0 else "$-$" + fmt(e) for i, (e, r) in
                                          enumerate(zip(emb.eliminados, emb.restantes))])[
        ["x", "etapa", "eliminados", "restantes", "rotulo"]].to_csv(res / "figuras_datos" / "embudo.csv", index=False)

    resumen = {
        "entrada": args.entrada, "salida": args.salida, "relatos_entrada": n,
        "umbral_coseno": UMBRAL, "minhash_permutaciones": N_PERM, "lsh_bandas": N_PERM // FILAS_BANDA,
        "lsh_filas_por_banda": FILAS_BANDA, "pasadas": pasadas,
        "pares_candidatos": int(total_cand), "pares_verificados": int(total_verif),
        "eliminados_casi_duplicado": k1, "eliminados_contradictorios": k2, "conservados": int((~quitar).sum()),
        "pct_conservado": round(100 * (~quitar).mean(), 2),
        "relatos_con_variantes": int(((~quitar) & (n_copias > 0)).sum()),
        "max_variantes_de_un_relato": int(n_copias.max()),
        "clases_final": {str(k): int(v) for k, v in sorted(clases_final.items())},
        "validacion": {"muestra": N_VALIDACION,
                       "pct_con_casi_duplicado_antes": round(float((nn_antes >= UMBRAL).mean() * 100), 2),
                       "pct_con_casi_duplicado_despues": round(float((nn_desp >= UMBRAL).mean() * 100), 2)},
        "segundos": round(time.time() - t0, 1),
    }
    (res / "casi_duplicados_resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")

    filas = [
        ["Relatos tras eliminar duplicados exactos", fmt(n)],
        ["Pasadas de MinHash-LSH", str(len(pasadas))],
        ["Pares candidatos propuestos por LSH", fmt(int(total_cand))],
        [f"Pares verificados (coseno $\\geq$ {str(UMBRAL).replace('.', '{,}')})", fmt(int(total_verif))],
        ["Relatos eliminados por casi duplicado", fmt(k1)],
        ["Relatos eliminados por etiqueta contradictoria", fmt(k2)],
        ["\\textbf{Relatos conservados}", f"\\textbf{{{fmt(int((~quitar).sum()))}}}"],
        ["Casi duplicados en muestra de 20\\,000, antes", f"{resumen['validacion']['pct_con_casi_duplicado_antes']:.1f}\\,\\%".replace(".", "{,}")],
        ["Casi duplicados en muestra de 20\\,000, después", f"{resumen['validacion']['pct_con_casi_duplicado_despues']:.1f}\\,\\%".replace(".", "{,}")],
    ]
    tex = ["\\begin{table}[H]", "\\begin{threeparttable}", "\\caption{Eliminación de Relatos Casi Duplicados}",
           "\\label{tab:casi_duplicados}", "\\renewcommand{\\arraystretch}{1.2}",
           "\\begin{tabular}{@{}L{10.5cm} r@{}}", "\\toprule", "\\textbf{Concepto} & \\textbf{Valor} \\\\", "\\midrule"]
    tex += [f"{a} & {b} \\\\" for a, b in filas]
    tex += ["\\bottomrule", "\\end{tabular}", "\\begin{tablenotes}",
            "\\item \\textit{Nota.} Coseno sobre TF-IDF de unigramas y bigramas; candidatos con MinHash de 63 permutaciones sobre las palabras y LSH de 21 bandas, en varias pasadas; "
            "la validación busca por fuerza bruta el relato más parecido dentro de una muestra aleatoria. Elaboración propia.",
            "\\end{tablenotes}", "\\end{threeparttable}", "\\end{table}", ""]
    (res / "tablas" / "tab_casi_duplicados.tex").write_text("\n".join(tex), encoding="utf-8")
    final = int((~quitar).sum())
    tex_cl = ["\\begin{table}[H]", "\\begin{threeparttable}", "\\caption{Distribución de Clases del Corpus Final}",
              "\\label{tab:clases_final}", "\\renewcommand{\\arraystretch}{1.2}",
              "\\begin{tabular}{@{}L{6.0cm} r r@{}}", "\\toprule", "\\textbf{Clase} & \\textbf{Relatos} & \\textbf{\\%} \\\\",
              "\\midrule"]
    for c, nom in ((0, "0: sin acoso sexual"), (1, "1: con acoso sexual")):
        tex_cl.append(f"{nom} & {fmt(clases_final[c])} & {100 * clases_final[c] / final:.1f} \\\\".replace(".", "{,}"))
    tex_cl += ["\\midrule", f"Total & {fmt(final)} & 100{{,}}0 \\\\", "\\bottomrule", "\\end{tabular}",
               "\\begin{tablenotes}", "\\item \\textit{Nota.} Elaboración propia.", "\\end{tablenotes}",
               "\\end{threeparttable}", "\\end{table}", ""]
    (res / "tablas" / "tab_clases_final.tex").write_text("\n".join(tex_cl), encoding="utf-8")

    log(f"Archivos: {args.salida}, {ruta_desc} ({time.time() - t0:.0f} s)", registro)
    (res / "log_casi_duplicados.txt").write_text("\n".join(registro) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
