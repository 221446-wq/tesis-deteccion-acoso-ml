# Guía de experimentación a partir de los antecedentes

Revisé **cómo experimentó** cada estudio de la bibliografía que tiene PDF disponible: qué datos y etiquetas usó, cómo dividió los datos, cómo trató el desbalance, qué modelos y valores probó, cómo evaluó y qué errores cometió. Al final hay una lista de control con lo que tu tesis ya hace y lo que conviene agregar para la experimentación con los relatos reales.

Gorissen (2023), Mohammadi (2024), Kharitonova (2025) y Hasan (2023) se revisaron el 30/11/2026, cuando llegaron sus PDF. Solo falta Udu (2025), una revisión sobre SMOTE que no es antecedente directo.

---

## 1. Comparación de las técnicas de experimentación

| Estudio | Datos y etiqueta | Partición | Desbalance | Modelos e hiperparámetros | Evaluación | Problemas detectados |
|---|---|---|---|---|---|---|
| **Wijaya et al. (2022)** | 2053 relatos en inglés (theprofessorisin.com): 1842 de ambiente hostil y 211 de intercambio condicionado. Etiquetas tomadas del conjunto de datos, sin acuerdo reportado | Una sola división entrenamiento/prueba, sin proporción indicada | SMOTE **antes** de dividir | TF-IDF + Naïve Bayes y KNN; no reportan hiperparámetros | Exactitud, P, R, F1, AUC (NB 0,95 frente a KNN 0,92) y métricas de la clase minoritaria | La prueba tiene ejemplos sintéticos: su matriz de confusión está casi equilibrada (397 y 411 aciertos) aunque los datos son 90/10. Sin validación cruzada ni prueba estadística |
| **Escobar et al. (2022)** | 52 411 tuits originales de #Cuéntalo. Dos codificadores etiquetaron unos 10 000, sin acuerdo reportado | El modelo se ajusta con la muestra codificada y se aplica al resto | — | Clasificador por frecuencia de palabras (WordStat) y LDA con 20 temas | Solo proporciones: 32 % con agresiones, 56 % sin agresiones, 12 % indefinidos | Ninguna métrica de desempeño; juzgan el modelo «muy bueno» por las proporciones resultantes |
| **Aguirre et al. (2022)** | Tuits; etiquetado con 4 niveles de confianza agrupados en 2 clases | No se describe | No se describe | BERT; no reportan hiperparámetros | Solo gráficos del entrenamiento | Sin tamaño de datos, sin conjunto de prueba y sin métricas |
| **Imbaquinga y Lara (2025)** | 1 369 139 mensajes de chat **en inglés** (Perverted-Justice). Etiqueta según el **autor**: agresor = 1, voluntario = 0 | Prueba de 154 554 mensajes; no se agrupan las conversaciones | SMOTE (no se aclara si solo en el entrenamiento) | MiniLM (embeddings) + LightGBM: 5000 árboles, tasa 0,015, profundidad 12. Umbral elegido entre 0,40 y 0,50 | Exactitud 97,24 % (la llaman «precisión»), F1 macro 96,16 %, métricas por clase y matriz de confusión | Etiqueta por autor y no por contenido; mensajes de una misma conversación en entrenamiento y prueba; umbral ajustado sin decir con qué datos; los niveles de alerta (0,10 y 0,90) no se validan; sin líneas base |
| **Cañete et al. (2020/2023)**, el artículo de BETO | Tareas de referencia en español (XNLI, NER, POS, etc.) | Divisiones oficiales de cada tarea | — | Búsqueda de hiperparámetros para el ajuste fino: lote {16, 32}, tasa {5e-5, 3e-5, 2e-5}, épocas {2, 3, 4}; decaimiento de pesos 0,01; calentamiento del 10 % y decaimiento lineal; longitud máxima de 128 | Comparación con el mejor mBERT publicado | Sin pruebas estadísticas ni varias semillas |
| **Gorissen et al. (2023)** | 599 591 mensajes públicos en neerlandés (2017–2018). Una autora etiquetó a mano los primeros 100 000 en orden alfabético: 1 = revelación de una experiencia propia; 0 = noticias, terceros, solo hashtag o sin contexto. Segundo anotador en 150 mensajes: κ = 0,878 | Los 100 000 etiquetados entrenan; el modelo se aplica al resto. Controlaron el sesgo del orden alfabético con 5000 mensajes al azar | — | Dos modelos binarios: uno para Twitter y otro para las demás plataformas. Detalles solo en el material suplementario | Revisaron 300 negativos por modelo en busca de falsos negativos (no hallaron ninguno). **No reportan métricas** en el artículo | Sin métricas de desempeño en el texto principal; el acuerdo se midió en una muestra sobrerrepresentada de positivos |
| **Mohammadi et al. (2024)** | 14 000 publicaciones de Gab y Reddit (EDOS), 24 % sexistas | Divisiones de EDOS; validación cruzada estratificada | Aumento de datos (borrado aleatorio, sinónimos, retrotraducción al neerlandés) hasta 42 000; SMOTE y ponderación de clases | Conjunto de varias versiones de BERT + CNN («CustomBERT»); SHAP para explicar | Exactitud, P, R y F1; frente a regresión logística, XGBoost, BERT, XLM-R y DistilBERT. CustomBERT: F1 0,76 | La exhaustividad es igual a la exactitud en todas las filas: métricas ponderadas, no macro. Sin pruebas estadísticas |
| **Kharitonova et al. (2025)** | Unos 1000 diálogos de tres turnos por categoría (foro Mediavida, España). κ = 0,55 en sexismo y 0,79 en racismo | Unos 800 diálogos de entrenamiento y 200 de desarrollo; **no hay prueba separada** | Sobremuestreo de la clase positiva en el entrenamiento | Regresión logística con TF-IDF, bolsa de n-gramas (spaCy) y BETO, con y sin contexto | P, R, F1, ROC-AUC y **McNemar exacto** entre modelos | BETO gana en F1, pero **ninguna diferencia es significativa** (sexismo: p > 0,20); el kappa en sexismo es solo moderado |
| **EXIST 2021**, Rodríguez-Sánchez et al. | Más de 11 000 textos. Guía escrita por expertas en género; estándar de oro de 2 expertos; 5 anotadores por texto y voto mayoritario | Prueba de otro periodo; **se quitan de la prueba los usuarios presentes en el entrenamiento** | Clases equilibradas por muestreo | Líneas base: **SVM con TF-IDF** y **clase mayoritaria** | Exactitud (clases equilibradas) y F1 macro. **Reporta el acuerdo:** κ = 0,74 y 87 % de acuerdo en español | Ninguno grave; es el estándar de referencia |
| **EXIST 2023**, Plaza et al. | 10 034 tuits; **6 anotadores de perfiles diversos por tuit**; se conservan los desacuerdos como etiquetas suaves | Entrenamiento, desarrollo y prueba (6920 / 1038 / 2076) | — | Líneas base mayoritaria, minoritaria y «oráculo» | Evaluación con etiqueta única (voto mayoritario) y con etiquetas suaves (ICM) | Ninguno grave; muestra que el desacuerdo entre anotadores es información, no ruido |

## 2. Lo que aportan las fuentes metodológicas

| Fuente | Qué recomienda | Aplicación a tu tesis |
|---|---|---|
| **Kapoor y Narayanan (2023)** | Taxonomía de la fuga: [L1.1] sin prueba separada; [L1.2] preprocesar o remuestrear con entrenamiento y prueba juntos; [L1.3] seleccionar variables con todos los datos; [L1.4] duplicados; [L2] variables ilegítimas (atajos); [L3.1] fuga temporal; [L3.2] dependencia entre entrenamiento y prueba; [L3.3] sesgo de muestreo en la prueba. Propone una **ficha de información del modelo** que responda cada punto | Agregar esa ficha como anexo. Tu procedimiento ya responde casi todos los puntos |
| **Yang et al. (2023)** | McNemar con una sola división tiene **poca potencia** porque el error estimado varía mucho. Proponen McNemar sobre una validación cruzada 5×2 por bloques | Con 400–600 relatos, la prueba tendrá unos 100. Conviene complementar el McNemar de la prueba con el 5×2 |
| **James et al. (2026)** | Reportar el acuerdo con **intervalo de confianza**, describir el diseño de anotación, considerar la prevalencia de las clases (el kappa baja con clases desbalanceadas) y **analizar dónde discrepan** los anotadores | Ajustar el criterio de HE1 y el informe del kappa |
| **Hasan et al. (2023)** | Revisión: el aprendizaje profundo supera a los modelos tradicionales en ciberacoso; los retos abiertos son los datos, el idioma y la generalización | Justifica comparar BETO con clasificadores clásicos, pero no garantiza que gane: Kharitonova y tu corpus simulado muestran empates |
| **Dutta et al. (2025)** | Las formas sutiles e implícitas están poco estudiadas; las definiciones varían entre disciplinas | Respalda HE3 (relatos sin términos explícitos) y el uso de una definición operativa en la guía de anotación |

## 3. Lecciones: qué copiar y qué evitar

**Copiar:**
1. **Una guía de anotación escrita por especialistas, con ejemplos positivos y negativos** (EXIST 2021 y 2023).
2. **Varios anotadores, con su acuerdo reportado** (EXIST: κ = 0,74). Conservar las etiquetas de cada anotador y no solo la final (EXIST 2023).
3. **Una categoría intermedia** para los casos dudosos. Escobar obtuvo un 12 % de «indefinidos»; tu formulario usa «Información insuficiente».
4. **Sacar de la prueba lo que se parece al entrenamiento.** EXIST quita los usuarios repetidos; tú quitas los casi duplicados.
5. **Líneas base de SVM con TF-IDF y de clase mayoritaria** (EXIST), además de tu línea léxica.
6. **Una búsqueda pequeña de hiperparámetros de BETO** con la grilla de sus autores (Cañete).
7. **Métricas de la clase minoritaria**, no solo globales. Wijaya muestra cómo un trabajo previo ocultaba el mal desempeño en la clase minoritaria.

**Evitar:**
1. Aplicar SMOTE o ajustar el TF-IDF antes de dividir los datos (Wijaya).
2. Asignar la etiqueta con un sustituto, como el autor del mensaje, en lugar del contenido (Imbaquinga).
3. Repartir textos de una misma fuente entre entrenamiento y prueba (Imbaquinga).
4. Ajustar el umbral de decisión mirando la prueba, o inventar niveles de alerta sin validarlos (Imbaquinga).
5. Reportar sin conjunto de prueba, sin métricas o solo con gráficos (Aguirre, Escobar).
6. Confundir exactitud con precisión (Imbaquinga).

## 4. Lista de control para la experimentación con los relatos reales

✅ = tu tesis ya lo hace o lo prevé · ⚠️ = conviene agregarlo

| # | Punto | Estado | Detalle |
|---|---|---|---|
| 1 | Guía de anotación revisada por especialistas | ✅ | Capítulo 3, Fase 1 |
| 2 | Dos anotadores independientes y kappa | ✅ | HE1, κ ≥ 0,61 |
| 3 | Kappa con IC 95 %, % de acuerdo y prevalencia | ⚠️ | James (2026). Sugerencia: decidir HE1 con el límite inferior del IC, o al menos reportarlo |
| 4 | Analizar y conservar los desacuerdos | ⚠️ | Guardar la etiqueta de cada anotador y describir en qué tipo de relatos discrepan (EXIST 2023) |
| 5 | Categoría para casos dudosos | ✅ | «Información insuficiente»; el modelo se evalúa sobre ellos aparte |
| 6 | Eliminar duplicados y casi duplicados antes de dividir | ✅ | Kapoor L1.4 / L3.2 |
| 7 | TF-IDF y SMOTE ajustados solo con el entrenamiento de cada pliegue | ✅ | Evita el error de Wijaya (Kapoor L1.2) |
| 8 | Etiqueta asignada por el contenido | ✅ | Evita el error de Imbaquinga |
| 9 | Buscar atajos (longitud, frases repetidas) | ✅ | Kapoor L2; pruebas de robustez del Cap. IV |
| 10 | Líneas base mayoritaria, léxica, SVM con TF-IDF y longitud | ✅ | Igual o más que EXIST |
| 11 | Métricas por clase, macro F1 y matriz de confusión con conteos | ✅ | |
| 12 | Búsqueda de hiperparámetros de BETO | ⚠️ | Hoy se fija tasa 2e-5, 2 épocas y lote 16. Con 400–600 relatos es barato probar la grilla de Cañete: tasa {2e-5, 3e-5, 5e-5} × épocas {2, 3, 4} × lote {16, 32} dentro de la validación cruzada |
| 13 | Varias semillas para BETO | ⚠️ | Recomendación propia (ningún antecedente revisado lo hace). Con pocos datos el ajuste fino varía con la semilla: conviene repetir con 3–5 semillas y reportar media y desviación |
| 14 | Umbral de decisión solo con datos de validación | ✅ | La tesis no ajusta umbral; si se hace, que sea dentro de la validación cruzada |
| 15 | McNemar e IC bootstrap en la prueba | ✅ | Capítulo 3 |
| 16 | McNemar 5×2 por bloques como complemento | ⚠️ | Yang (2023): da más potencia con una prueba pequeña |
| 17 | Ficha del modelo y ficha de información sobre fuga | ⚠️ | El Cap. 3 prevé la ficha técnica (Liang). Agregar como anexo la ficha de Kapoor con la respuesta a cada tipo de fuga |
| 18 | Reportar tamaño de datos, partición, hiperparámetros, semillas y tiempos | ✅ | Capítulo 4 |

## 5. Conclusión

Comparada con sus antecedentes directos, tu experimentación ya es **más rigurosa** que Wijaya, Escobar, Aguirre e Imbaquinga, y se parece al estándar de EXIST: líneas base, ningún paso ajustado con la prueba, eliminación de casi duplicados, intervalos de confianza y pruebas estadísticas. Los cinco puntos ⚠️ (3, 4, 12, 13 y 16, más la ficha del punto 17) son los que la acercarían a ese estándar cuando lleguen los relatos reales. Todos son baratos con una muestra de 400–600 relatos.

**Correcciones hechas en la tesis al leer los artículos (26/11/2026):**
- Imbaquinga y Lara (2025) trabajaron con un corpus **en inglés**, no en español. Se corrigieron la introducción, la tabla de antecedentes y el análisis comparativo del Cap. 2.
- Su 97,24 % es **exactitud**, no precisión. Se corrigió en el Cap. 2.
- La crítica a Wijaya et al. (2022) se reforzó con la evidencia de su matriz de confusión.

## Actualización (26/11/2026)

Los puntos ⚠️ 3, 4, 12, 13, 16 y 17 ya están incorporados en la tesis:
- **Cap. 2:** kappa con intervalo, prevalencia y análisis de desacuerdos; McNemar 5×2 por bloques; grilla de hiperparámetros de BETO y variación por semilla.
- **Cap. 3:** criterio de HE1 con IC 95 % (no concluyente si el límite inferior queda por debajo de 0,61); conservación y análisis de desacuerdos; grilla de BETO; cinco semillas con decisión estable si coincide en todas; McNemar 5×2 como complemento; Algoritmo 1 actualizado.
- **Cap. 4:** explica por qué la grilla, las semillas y el McNemar 5×2 no se aplicaron al corpus simulado.
- **Anexo D:** ficha de control de la fuga de información (Kapoor y Narayanan, 2023), llenada con las comprobaciones del corpus simulado.

Lo que sigue pendiente es **el código**: los scripts todavía no incluyen la grilla de BETO, las semillas, el McNemar 5×2 ni el kappa con intervalo. Hay que agregarlos antes de procesar los relatos reales.

## Actualización (30/11/2026): artículos agregados por la autora

Se leyeron Gorissen (2023), Mohammadi (2024), Kharitonova (2025), Hasan (2023), Schröer (2021) y James et al. (2023). Lo que cambió en la tesis:

- **Kharitonova (2025):** la tesis decía en cinco lugares que BETO «superó con claridad» a la regresión logística. El artículo reporta un F1 mayor, pero su propia prueba de McNemar no encontró diferencias significativas, con unos 200 diálogos de evaluación. Se corrigieron la introducción, el Cap. 1, el Cap. 2 (tabla, ficha y análisis) y las conclusiones. También se corrigió que el ROC-AUC de 0,94 en racismo es del modelo **sin** contexto. En el Cap. 4 se añadió que el empate del corpus simulado coincide con este antecedente.
- **Mohammadi (2024):** el artículo no dice que sus métricas sean ponderadas. Se deduce porque la exhaustividad es idéntica a la exactitud en todos los modelos. La tesis ahora lo explica así.
- **James et al. (2023):** el libro respalda el bootstrap, el método de Holm y la SVM, pero **no trata la V de Cramér**. En el Cap. 4 se cambió la cita por Cramér (1946) y se aclaró que el cálculo usa la corrección de sesgo de Bergsma (2013), que es la que aplica el cuaderno.
- **Gorissen (2023), Hasan (2023) y Schröer (2021):** lo que dice la tesis coincide con los artículos.

**Lección nueva para la tesis.** Kharitonova muestra exactamente el riesgo que la tesis quiere evitar: con una evaluación pequeña, una diferencia de F1 no basta. Eso respalda el McNemar 5×2 por bloques y la comparación con la línea base léxica. Además, su kappa de 0,55 en sexismo muestra que el umbral de 0,61 de HE1 no es seguro: la guía de anotación y el piloto son decisivos.
