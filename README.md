# Modelo BETO con ajuste fino para la clasificación binaria de acoso sexual en relatos de estudiantes de la UNSAAC

**Autora:** Pamela Diaz Misme · **Asesor:** Mgt. Raúl Huillca Huallparimachi
Escuela Profesional de Ingeniería Informática y de Sistemas, Universidad Nacional de San Antonio Abad del Cusco

Este repositorio contiene el código, los cuadernos, los resultados y la fuente LaTeX de la tesis. Con él se puede repetir todo el procedimiento, desde la limpieza del formulario hasta el contraste de hipótesis, y obtener los mismos resultados que se informan en los capítulos IV y V.

> **El corpus es simulado.** La recolección real de relatos (400 a 600) todavía no se ha realizado. El procedimiento se desarrolló y validó con un corpus **simulado** de 1 070 832 respuestas que reproduce la estructura del formulario de recolección y los problemas esperados en los datos reales: duplicados, datos personales, faltas de ortografía, casos ambiguos y etiquetas contradictorias. Los resultados validan el procedimiento; no describen a los estudiantes de la UNSAAC ni anticipan el desempeño con relatos reales.

---

## 1. Resultados principales

| Aspecto | Resultado con el corpus simulado |
|---|---|
| Limpieza | 1 070 832 respuestas → **571 217 relatos** anonimizados (39,3 % con acoso). |
| Modelo elegido (m*) | BETO con ponderación de clases: macro F1 **0,967** y exhaustividad **0,999** en 114 244 relatos de prueba. |
| Hipótesis general | Se rechaza H0: m* supera a la línea base léxica en +0,277 de macro F1 (p < 0,001). |
| HE1 | No contrastable: el corpus simulado tiene una sola etiqueta por relato. |
| HE2 | Se acepta: la ponderación sube la exhaustividad de BETO de 0,940 a 0,999. |
| HE3 | Se acepta: m* detecta el 99,8 % de los relatos con acoso sin términos explícitos (la línea léxica, ninguno). |
| Frente a los modelos clásicos | Empate estadístico con regresión logística, SVM y Naïve Bayes con TF-IDF, que se entrenan entre 70 y 80 veces más rápido. |

## 2. Qué hay en el repositorio

```
.
├── README.md                ← este archivo
├── requirements.txt         ← versiones exactas de las bibliotecas
├── scripts/                 ← código del procedimiento, en orden de ejecución
├── notebooks/               ← cuadernos ejecutados (.ipynb) y su versión para navegador (.html)
│   ├── 01_limpieza_y_EDA        limpieza y análisis exploratorio (cap. IV, fase 1)
│   ├── 02_experimentacion       modelos, prueba, hipótesis, robustez y errores (cap. IV, fases 2 y 3)
│   ├── 03_discusion             resultados por objetivo, discusión con los antecedentes y conclusiones (cap. V)
│   └── 04_probar_modelo         clasificar relatos nuevos con el modelo m* (requiere el modelo descomprimido)
├── resultados/              ← métricas, predicciones, tablas y figuras que producen los scripts y cuadernos
├── Plan Tesis/              ← fuente LaTeX de la tesis y PDF compilado
└── articulos_bibliografia/  ← lista de las fuentes consultadas (los PDF no se incluyen por derechos de autor)
```

Para **leer** los resultados no hace falta instalar nada: abra `Plan Tesis/221446_PAMELA_DIAZ_MISME.pdf` o los archivos `notebooks/*.html` en un navegador.

**Lo que no está en el repositorio:**
- El **corpus** y el **modelo entrenado**, por su tamaño (más de 2 GB). Van en el paquete `Entrega_Datos_y_Modelo.zip`; ver la sección 4.
- Las **claves de retiro** de los participantes (`claves_retiro.csv`). Son de acceso restringido y no se usan en el análisis ni en el modelado.
- Los entornos de Python y los archivos auxiliares de LaTeX, que se regeneran.

## 3. Requisitos

| Componente | Requisito |
|---|---|
| Sistema | Linux; se probó en Ubuntu 22.04 y es compatible con Ubuntu 24.04 |
| Python | **3.12** con el módulo `lzma` (el Python de Ubuntu lo trae) |
| GPU | NVIDIA con al menos 4 GB y controlador compatible con CUDA 12.4. Solo la usa el paso 6 (BETO). |
| RAM | 8 GB |
| Disco | Unos 10 GB libres (entorno de Python, datos y modelos) |
| Internet | Solo para instalar las bibliotecas y descargar el modelo base de BETO la primera vez |
| LaTeX (opcional) | `texlive-full` y `latexmk`, solo para recompilar la tesis |

## 4. Instalación

```bash
# 1) Clonar el repositorio
git clone https://github.com/221446-wq/tesis-deteccion-acoso-ml.git tesis
cd tesis

# 2) Crear el entorno de Python e instalar las bibliotecas
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import lzma, simplemma"      # debe terminar sin error

# 3) Añadir los datos: descargar Entrega_Datos_y_Modelo.zip (535 MB) desde Google Drive
#    y descomprimirlo AQUÍ, en la carpeta raíz
#    Enlace: https://drive.google.com/file/d/1id0Ew5hwTNYYX3SA3HYLMnN4yd9pLmhy/view?usp=sharing
unzip Entrega_Datos_y_Modelo.zip        # crea corpus/ y modelos/
```

**Descarga de los datos.** El paquete está en Google Drive: **[Entrega_Datos_y_Modelo.zip](https://drive.google.com/file/d/1id0Ew5hwTNYYX3SA3HYLMnN4yd9pLmhy/view?usp=sharing)**. Como pesa más de 100 MB, Drive avisa que no puede analizarlo en busca de virus; pulse «Descargar de todos modos». Para descargarlo desde la terminal: `pip install gdown` y luego `gdown "https://drive.google.com/file/d/1id0Ew5hwTNYYX3SA3HYLMnN4yd9pLmhy/view?usp=sharing"`.

Después del paso 3 deben existir `corpus/formulario_etiquetado.csv` (el formulario simulado, entrada de todo el procedimiento), `corpus/limpio/`, `corpus/particiones/` y `modelos/beto_ponderacion/`.

Si `python -c "import lzma, simplemma"` falla, su Python se compiló sin `liblzma-dev`. Use el Python 3.12 del sistema: sin `lzma` no se puede lematizar, y los pasos 1 y 4 se detienen con un aviso.

## 5. Cómo obtener los mismos resultados

Hay dos formas, según el tiempo disponible. Todos los comandos se ejecutan **desde la carpeta raíz** y con el entorno activado (`source .venv/bin/activate`). La semilla está fijada en 42 en todos los pasos.

### Opción A: repetir el análisis con las predicciones de BETO ya calculadas (unos 15 minutos)

Repite la limpieza, los modelos clásicos y los tres cuadernos, y reutiliza las predicciones de BETO guardadas en `resultados/03_experimentos/beto/`. El paso 6 detecta que ya existen y no vuelve a entrenar.

### Opción B: repetir todo desde cero, incluido el entrenamiento de BETO (unas 4 horas con GPU)

Antes de empezar, aparte los resultados de BETO incluidos en el repositorio, para que el paso 6 vuelva a entrenar:

```bash
mv resultados/03_experimentos/beto resultados/03_experimentos/beto_publicado
```

### Pasos (los mismos en las dos opciones)

| Paso | Comando | Tiempo aprox. |
|---|---|---|
| 1. Limpieza y anonimización | `python scripts/01_limpieza.py --entrada corpus/formulario_etiquetado.csv --salida-datos corpus/limpio --salida-resultados resultados/01_limpieza` | 4 min |
| 2. Casi duplicados | `python scripts/02_casi_duplicados.py --entrada corpus/limpio/corpus_limpio.csv --salida corpus/limpio/corpus_final.csv --resultados resultados/01_limpieza` | 5 min |
| 3. Partición | `python scripts/03_particion.py` | 5 s |
| 4. Prueba sin frases plantilla | `python scripts/03b_prueba_sin_plantillas.py` | 20 s |
| 5. Modelos clásicos y líneas base | `python scripts/04_modelos_clasicos.py` | 2 min |
| 6. Ajuste fino de BETO | `python scripts/05_beto.py` | 4 h en una RTX 3050 (opción B); 1 a 3 min en la opción A, que solo prepara los textos y no entrena |
| 7. Cuadernos | `python scripts/ejecutar_cuadernos.py` | 2 min |

Los tiempos son los de un equipo de 12 núcleos, 8 GB de RAM y una GPU RTX 3050 de 4 GB. Los pasos 1, 2, 5 y 7 reparten el trabajo entre los núcleos de la CPU; el resultado es el mismo que con un solo núcleo. Si el equipo tiene poca RAM, use `python scripts/ejecutar_cuadernos.py --uno-por-uno`. El paso 6 se puede interrumpir y reanudar: cada pliegue guarda su resultado. En una GPU anterior a la serie RTX, como la Quadro P2000, el paso 6 usa FP32 automáticamente y tarda más.

## 6. Cómo comprobar que obtuvo los mismos resultados

| Después del paso | Qué debe ver | Dónde |
|---|---|---|
| 1 | `861267 relatos conservados de 1070832` | `resultados/01_limpieza/log_limpieza.txt` |
| 2 | `conservados: 571217` | `resultados/01_limpieza/log_casi_duplicados.txt` |
| 3 | desarrollo 456 973, prueba 114 244, modelado 50 000 (39,26 % con acoso en todos) | `corpus/particiones/particion_resumen.json` |
| 5 | NB con SMOTE: macro F1 0,9674 en la prueba | `resultados/03_experimentos/resultados_prueba.csv` |
| 6 | BETO con ponderación: macro F1 0,9669 y exhaustividad 0,9990 | `resultados/03_experimentos/resultados_prueba.csv` |
| 7 | Última celda del cuaderno 03: «Todas las cifras citadas coinciden con los datos» | `notebooks/03_discusion.html`, sección 8 |

La celda final del cuaderno 03 recalcula las cifras que citan el capítulo V y las conclusiones, y se detiene si alguna no coincide.

**Qué es idéntico y qué puede variar:**
- La limpieza, la partición, las líneas base y los nueve modelos clásicos dan **exactamente** los mismos resultados en cada ejecución; se comprobó archivo por archivo.
- El entrenamiento de BETO en GPU (opción B) **no es idéntico bit a bit** entre ejecuciones, por cómo la GPU ordena las sumas en paralelo. Al repetirlo para la tesis, el macro F1 cambió como máximo 0,0001, y la precisión y la exhaustividad de BETO sin tratamiento hasta 0,006. La configuración elegida y las decisiones sobre las hipótesis no cambiaron. Si en la opción B la celda final del cuaderno 03 señala alguna cifra de BETO, por ejemplo el número exacto de falsos negativos, se debe a esta variación y no a un error.

## 7. Probar el modelo con relatos nuevos

Con el modelo descomprimido (sección 4) se puede clasificar cualquier relato. La forma más cómoda es el cuaderno **`notebooks/04_probar_modelo.ipynb`**: se escribe el relato en una celda, se ejecuta y muestra la clase, la probabilidad y las palabras que más influyeron. Cuaderno y script aplican la misma preparación que recibió el texto de entrenamiento (anonimización, sin emojis); con una probabilidad de acoso de 0,5 o más, el relato se clasifica como «con acoso sexual», igual que en la evaluación.

También puede hacerse desde la terminal:

```bash
# uno o varios relatos entre comillas
python scripts/06_predecir.py "el profesor me dijo que si salía con él me subía la nota"

# modo interactivo: escriba un relato y pulse Enter (línea vacía para salir)
python scripts/06_predecir.py

# un archivo de texto con un relato por línea
python scripts/06_predecir.py --archivo relatos.txt
```

Por defecto usa el modelo elegido, m* (`modelos/beto_ponderacion`); con `--modelo modelos/beto_sin_tratamiento` se prueba el otro. Funciona sin GPU (`--cpu`), solo más lento.

**Importante:** el modelo se entrenó con un corpus **simulado**. Sirve para probar el procedimiento, no para decidir sobre casos reales, y puede equivocarse con relatos que se alejan de las plantillas del corpus.

## 8. Recompilar la tesis

```bash
cd "Plan Tesis"
latexmk -pdf 221446_PAMELA_DIAZ_MISME.tex
```

`latexmk` ejecuta pdfLaTeX, BibTeX y pdfLaTeX las veces necesarias. Las figuras del capítulo IV (`imagenes/cap4/`) y del capítulo V (`imagenes/cap5/`) son copias de las que genera el paso 7 en `resultados/*/figuras/tesis/`, en PDF vectorial.

## 9. Correspondencia entre la tesis, el código y los resultados

| Sección de la tesis | Script | Cuaderno | Resultados |
|---|---|---|---|
| 4.2 Limpieza y anonimización | `01_limpieza.py` | 01, parte I | `resultados/01_limpieza/` |
| 4.2 Casi duplicados | `02_casi_duplicados.py` | 01, sección 3b | `resultados/01_limpieza/` |
| 4.2 Análisis exploratorio | — | 01, parte II | `resultados/02_eda/` |
| 4.3 Partición | `03_particion.py` | 02, sección 1 | `corpus/particiones/` |
| 4.3 Líneas base y modelos clásicos | `04_modelos_clasicos.py` | 02, secciones 2–3 | `resultados/03_experimentos/clasicos/` |
| 4.3 Ajuste fino de BETO | `05_beto.py` | 02, sección 3 | `resultados/03_experimentos/beto/` |
| 4.4 Prueba, hipótesis, errores, costo y reproducibilidad | — | 02, secciones 4–8 | `resultados/03_experimentos/` |
| 4.4 Robustez sin frases plantilla | `03b_prueba_sin_plantillas.py` | 02, sección 6 | `corpus/particiones/` |
| Capítulo V: resultados, discusión, aportes y conclusiones | — | 03 | `resultados/04_discusion/` |

## 10. Consideraciones éticas

- Todo el procesamiento se hace en el equipo local; los relatos no se envían a servicios externos.
- Las claves de retiro se guardan aparte, con acceso restringido, y no forman parte del repositorio.
- El modelo es una herramienta de **apoyo a la revisión humana**. No debe usarse para sancionar ni para identificar a personas.
