<<<<<<< HEAD
# MusicInsight AI: predicción de popularidad de canciones (Spotify Tracks)

Evaluación Final Transversal, MLY1101 Machine Learning, Caso C.
Grupo: Bastián Román, Sebastián Aird, Ignacio Gómez y Vicente Contreras.

> Todas las cifras de este documento salen de la ejecución completa de `notebooks/MUSICINSIGHT_AI_EFT.ipynb` en Colab (85 celdas, 44 de código con salida y ninguna con error). El informe completo está en `INFORME_TECNICO_MUSICINSIGHT_AI_EFT.docx`.

## 1. Descripción del problema de negocio

Una plataforma de música recibe más canciones nuevas de las que su equipo de curaduría puede escuchar. Si cada canción tiene una probabilidad estimada de ser popular, el equipo puede revisar primero las mejor puntuadas y dejar para después el resto. El modelo no decide qué se promociona: ordena la lista de revisión.

Dos preguntas guían el trabajo:

1. Con las características de audio, los géneros y los metadatos de una canción, ¿cuál es la probabilidad de que esté en el 20 % más popular del catálogo?
2. ¿Esa probabilidad sigue siendo útil cuando la canción es de un artista que el modelo nunca vio?

La segunda pregunta cambió el planteamiento del proyecto. Un artista tiene muchas canciones, y si las particiones de entrenamiento y prueba se hacen al azar, el modelo reconoce al artista y al álbum y acierta por eso. Medimos los dos casos por separado: canciones del catálogo conocido (escenario A) y canciones de artistas nuevos (escenario B).

## 2. Objetivos

Objetivo general: construir y evaluar un clasificador que estime si una canción pertenece al 20 % más popular, y medir cuánto de su acierto se mantiene con artistas nuevos.

Objetivos específicos:

- Definir la variable objetivo con el cuantil 80 de la popularidad (P80), no con el número 80.
- Comparar al menos dos modelos supervisados y optimizar sus hiperparámetros.
- Evaluar técnicas de ensamble con métricas que no dependan del umbral de decisión.
- Medir la generalización con validación cruzada, incluida una versión agrupada por artista.
- Segmentar el catálogo con aprendizaje no supervisado.
- Revisar sesgos, límites y usos adecuados del modelo.

## 3. KPIs

| Indicador | Qué mide |
|---|---|
| PR-AUC (métrica principal) | Calidad del orden de las canciones. No depende del umbral y es adecuada con 20 % de positivos. |
| ROC-AUC | Capacidad de separar populares de no populares. |
| Recall | De las canciones realmente populares, cuántas detecta el modelo. |
| Precision | De las que el modelo marca como populares, cuántas lo son. |
| F1 | Balance entre precision y recall, con el umbral elegido en Validación. |
| Precisión en el 20 % mejor puntuado | KPI de negocio: de las canciones que el equipo revisaría primero, qué porcentaje es popular. El azar da 20 %. |

La exactitud (accuracy) se informa pero no se usa para decidir: un modelo que diga siempre «no popular» acierta 80 %.

## 4. Fuentes de datos

Se usa el archivo `Spotify_Tracks_Dataset.csv` del caso C: 114.000 filas y 21 columnas. Cada fila es una canción en un género; la misma canción puede aparecer en varios géneros. Hay 114 géneros con 1.000 canciones cada uno. Las columnas incluyen identificadores, nombre de la canción, artistas, álbum, género, popularidad (0 a 100) y variables de audio (danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo, duración, tonalidad, modo y compás), además de la marca de contenido explícito.

El autor del conjunto es Maharshi Pandya. Su ficha describe la recopilación con Spotify Web API y Python. [Spotify Tracks Dataset en Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset). El material del curso no documenta el año ni el método exacto de captura, así que la popularidad se interpreta como una medición en un momento desconocido.

## 5. Preparación y análisis exploratorio

### Consolidación

- Una fila por `track_id`, uniendo los géneros de cada canción. Cuando un mismo `track_id` tenía popularidades distintas (720 casos) se usó la mediana.
- Se eliminaron las canciones con popularidad 0: 16.020 filas originales tenían puntaje cero y, después de consolidar por mediana, se excluyeron 9.395 canciones únicas. El CSV no explica qué representa un puntaje cero. El análisis se limita a canciones con puntaje positivo.
- Quedaron 80.346 canciones únicas.

### Variable objetivo

Por recomendación del profesor, definimos la clase popular con el percentil 80 del catálogo elegible. El corte de popularidad es P80 = 54. Las canciones empatadas en ese valor se reparten por `track_id` hasta tener exactamente 16.069 populares (20,00 %).

### Particiones del escenario A

Se trabaja con una muestra estratificada de 16.069 canciones (20 %). De ella sale el Test de 3.214 canciones (con 20 % de populares) y una Validación de 2.557. El resto del catálogo se suma al entrenamiento, que queda con 70.481 canciones. Se verificó que ninguna obra (artista y título) ni ningún `track_id` esté en más de una partición.

### Hallazgos del EDA

- El género es la señal más fuerte: el porcentaje de canciones populares va de casi 0 % en algunos géneros a más de 90 % en otros.
- Las variables de audio separan menos: las medianas de populares y no populares se parecen y las distribuciones se superponen.
- Entre las variables de audio hay dos pares correlacionados (energy con loudness y energy con acousticness, |r| cercano a 0,75).
- Las figuras del EDA están en `images/ejecucion_colab/` (salidas del notebook ejecutado). `images/genero.png` y `images/audio_cajas.png` resumen los dos hallazgos anteriores.

## 6. Metodología

Se siguió CRISP-DM: comprensión del negocio, comprensión y preparación de los datos, modelado, evaluación y despliegue (modelo guardado en `models/`). El orden de trabajo fue:

1. Escenario A, con particiones aleatorias.
2. Revisión de la evaluación: las particiones aleatorias dejan al mismo artista en entrenamiento y prueba. Eso se confirma en la importancia de variables, donde `artista`, `disco` y los promedios históricos por artista están entre las más usadas.
3. Escenario B, con particiones agrupadas por artista y sin variables de identidad.

## 7. Modelos

### Escenario A (catálogo conocido)

Se compararon cuatro modelos con validación cruzada y los géneros resumidos con PCA (90 % de la varianza): regresión logística, Extra Trees, XGBoost y LightGBM. El mejor fue Extra Trees (F1 medio 0,717 y PR-AUC 0,797).

La solución principal usa dos CatBoost combinados. El primero usa audio, géneros, artista y álbum. El segundo agrega variables históricas (promedio de popularidad por artista y álbum y una estimación a partir del texto del título y artista) calculadas con validación cruzada interna para que cada canción no vea su propia etiqueta. Un peso elegido en Validación mezcla ambas probabilidades.

### Escenario B (artistas nuevos)

La partición se hace por artista principal. Un músico puede aparecer como colaborador en otras particiones. Se quitan las variables que identifican al artista o al álbum, ya que no existen para un artista nuevo. Los predictores son audio (14 variables), géneros en formato 0/1 y metadatos del título (cantidad de artistas, cantidad de géneros, colaboración, versión especial y largo del título).

Modelos comparados: regresión logística, Extra Trees, LightGBM, CatBoost con parámetros por defecto, CatBoost optimizado y un Voting suave que promedia las probabilidades de CatBoost optimizado, LightGBM y Extra Trees.

### Selección de predictores

Se hicieron tres análisis:

- Razón de odds por +1 desviación estándar con regresión logística, conservando variables que alejan el OR de 1 en al menos 5 %.
- Selección hacia adelante y hacia atrás con regresión logística y PR-AUC, con validación agrupada por artista (celda 17.2b).
- Prueba de la selección de audio dentro de cada pliegue de validación cruzada, para no usar etiquetas de los pliegues reservados. Los modelos finales usan las 14 variables de audio.

Resultado de la ejecución en Colab. Con el criterio del 5 %, 10 de las 14 variables de audio tienen efecto práctico; no lo tienen `loudness`, `key`, `mode` y `time_signature`. La instrumentalness es la variable que más baja las odds de ser popular (OR 0,674 por +1 desviación estándar) y `danceability` y `explicit` son las que más las suben (OR 1,152 y 1,129). Hay dos pares redundantes: energy con loudness (r = 0,75) y energy con acousticness (r = −0,71). Al hacer la selección de audio dentro de cada pliegue, el PR-AUC es el mismo que con las 14 variables (0,6124), así que los modelos finales conservan las 14. Reemplazar los géneros 0/1 por componentes principales (90 % de la varianza) da 0,6368 ± 0,0252, una diferencia que con tres pliegues no se distingue del ruido. La selección hacia adelante y hacia atrás (17 candidatas: 14 de audio y 3 de metadatos) conserva 7 variables en cada sentido, y los dos métodos eligen las mismas: cantidad de géneros, `danceability`, `explicit`, `instrumentalness`, `liveness`, `speechiness` y `tempo`. `energy`, `acousticness`, `duration_ms` y `valence` tienen efecto práctico según la razón de odds, pero ningún método secuencial las conserva. Como los métodos que usan la etiqueta no coinciden del todo con la razón de odds y la selección dentro de cada pliegue no mejora el PR-AUC, los modelos finales conservan las 14 variables de audio.

## 8. Optimización de hiperparámetros y ensambles

### Escenario A

| Comparación | Resultado |
|---|---|
| CatBoost inicial frente a optimizado (F1, 3 pliegues externos) | 0,7316 frente a 0,7317 |
| CatBoost inicial frente a optimizado (PR-AUC) | 0,8257 frente a 0,8247 |
| Blending (15 % base, 85 % enriquecido) frente a enriquecido solo, F1 en Validación | 0,7565 frente a 0,7538 |
| Lo mismo, PR-AUC en Validación | 0,8447 frente a 0,8433 |

La optimización no mejoró el resultado ni redujo la dispersión entre pliegues. El CatBoost inicial ya estaba dentro de la grilla de búsqueda, así que esta comparación subestima el efecto de optimizar. Con 2.557 canciones de Validación, la incertidumbre del F1 es de unos ±0,01, por lo que la diferencia de +0,0027 del blending no se distingue del azar. Las diferencias de precision y recall se deben en gran parte a que cada modelo usa su propio umbral. Además, los pesos elegidos en los tres pliegues de la validación anidada fueron 0,65, 0,80 y 0,65 para el modelo enriquecido, y el 0,85 final queda fuera de ese rango. Concluimos que el blending rinde de forma equivalente al CatBoost enriquecido.

### Escenario B

Se compara con los mismos tres pliegues externos agrupados por artista y con PR-AUC, que no depende del umbral. Para IE9 se compara CatBoost por defecto con CatBoost optimizado mediante una búsqueda aleatoria interna, también agrupada por artista. Para IE10 se compara el Voting con el mejor de todos los modelos individuales.

| Modelo | PR-AUC | Desv. | ROC-AUC | Precisión top 20 % |
|---|---|---|---|---|
| Línea base (prevalencia) | 0,1955 | 0,0022 | 0,5000 | 0,1955 |
| Regresión logística | 0,5672 | 0,0309 | 0,8407 | 0,5327 |
| Extra Trees | 0,6254 | 0,0239 | 0,8669 | 0,5844 |
| LightGBM | 0,6184 | 0,0242 | 0,8653 | 0,5800 |
| CatBoost por defecto | 0,6225 | 0,0265 | 0,8683 | 0,5892 |
| CatBoost optimizado | 0,6159 | 0,0253 | 0,8655 | 0,5833 |
| Voting (CatBoost + LightGBM + Extra Trees) | 0,6304 | 0,0243 | 0,8713 | 0,5887 |

IE9: CatBoost optimizado menos CatBoost por defecto, por pliegue: −0,0053, −0,0078 y −0,0065 (promedio −0,0065). La optimización empeora el PR-AUC en los tres pliegues.

IE10: Voting menos Extra Trees, por pliegue: +0,0041, +0,0048 y +0,0059 (promedio cercano a +0,005). El signo es el mismo en los tres pliegues, pero la ventaja es pequeña y el criterio fijado de antemano pide al menos 0,005, así que se consideran equivalentes.

Selección: la regla elige el modelo más simple a 0,005 o menos del mejor PR-AUC. El mejor fue Voting (0,6304) y se eligió Extra Trees (0,6254). Umbral elegido en Validación: 0,2409.

## 9. Evaluación de resultados

### Escenario A, Test de 3.214 canciones

| Métrica | Valor |
|---|---|
| Accuracy | 0,906 |
| Precision | 0,740 |
| Recall | 0,816 |
| F1 | 0,777 |
| ROC-AUC | 0,950 |
| PR-AUC | 0,855 |
| Brier | 0,066 |

La validación cruzada anidada del proceso completo (3 pliegues externos agrupados por obra) dio F1 0,756 ± 0,008 y PR-AUC 0,841 ± 0,006. Agrupar por obra equivale a una división aleatoria, porque cada obra aparece una sola vez, así que estas cifras describen el catálogo conocido.

Dentro del Test, las canciones de artistas que sí estaban en el entrenamiento (2.896) tienen F1 de 0,791 y las de artistas que no estaban (318) tienen F1 de 0,671. Es una primera señal de que el desempeño baja con artistas nuevos.

### Escenario B, artistas nuevos

Partición por artista: entrenamiento 51.000 canciones (10.904 artistas), Validación 12.456 (2.698 artistas) y Test 16.890 (3.477 artistas). Ningún artista principal aparece en más de una partición.

Modelo elegido: Extra Trees, con umbral 0,2409. Test de 16.890 canciones de artistas que el modelo nunca vio, intervalos de confianza por bootstrap de artistas:

| Métrica | Valor | IC 95 % |
|---|---|---|
| Accuracy | 0,8223 | |
| Precision | 0,5324 | |
| Recall | 0,8286 | |
| F1 | 0,6483 | 0,605 a 0,688 |
| ROC-AUC | 0,9009 | |
| PR-AUC | 0,7099 | 0,660 a 0,756 |
| Precisión en el 20 % mejor puntuado | 0,6492 | 0,581 a 0,717 |

Entre el 20 % de canciones con mayor puntaje, 64,9 % son populares; el azar daría 19,8 %. El PR-AUC pasa de 0,855 (escenario A) a 0,710. El Test queda por encima de la validación cruzada de Extra Trees (0,625): son conjuntos de artistas distintos y la validación entrena con menos datos, así que conviene citar ambas cifras como un rango.

Ablación por bloques (PR-AUC, 3 pliegues, media ± desviación; azar = 0,20):

| Variante | Pliegues aleatorios | Pliegues por artista |
|---|---|---|
| 1. Solo audio | 0,3601 ± 0,0039 | 0,3442 ± 0,0060 |
| 2. + géneros | 0,6587 ± 0,0072 | 0,6048 ± 0,0164 |
| 3. + metadatos del título y créditos | 0,6640 ± 0,0054 | 0,6124 ± 0,0198 |
| 4. + identidad del artista y álbum | 0,7975 ± 0,0047 | 0,5819 ± 0,0111 |

Agregar la identidad del artista y del álbum suma 0,133 con pliegues aleatorios y resta 0,031 con pliegues por artista. Esa ganancia es memoria del artista y no capacidad de anticipar canciones nuevas. Por eso el escenario B no usa esas variables. La importancia por permutación de bloques, calculada en Validación, muestra que el modelo depende sobre todo del género (caída de PR-AUC de 0,452), luego del audio (0,042) y de los metadatos del título (0,018).

Matriz de confusión del Test del escenario B: de las 3.338 canciones populares, el modelo detecta 2.766 (82,9 %) y pierde 572 (17,1 %). De las 13.552 no populares, marca 2.429 como populares (17,9 %). Los falsos positivos tienen popularidad media 35, frente a 28 en los verdaderos negativos. La figura con la matriz en porcentaje y los cuadrantes de predicción está en `images/confusion_cuadrante.png`.

### Segmentación no supervisada

Se compararon K-Means, mezcla gaussiana y agrupamiento jerárquico con silhouette y Davies-Bouldin, y se agregó DBSCAN como referencia por densidad. Los segmentos se describen con un mapa de calor de su perfil y se dibujan en dos dimensiones con PCA, ICA y t-SNE, coloreados por segmento y por popularidad.

Resultado de la ejecución en Colab, con 10 variables de audio estandarizadas. Con K = 2 el mejor silhouette es el de K-Means (0,241), pero solo separa canciones tranquilas de canciones intensas, así que se exigió al menos 3 segmentos. Con K ≥ 3 el mejor fue el agrupamiento jerárquico de Ward con K = 3 (silhouette 0,199 y Davies-Bouldin 1,77). La concordancia entre técnicas es baja (índice de Rand ajustado entre 0,03 y 0,26), señal de que los grupos no están bien separados. DBSCAN encontró 2 grupos y dejó 3,3 % de canciones como ruido.

| Segmento | Perfil | Canciones populares |
|---|---|---|
| 1 | acústicas, instrumentales, más largas, poca energía | 19,2 % |
| 2 | energéticas, bailables, volumen alto | 21,0 % |
| 3 | grabaciones en vivo y mucho habla, energía alta | 8,8 % |

El segmento 3 tiene menos de la mitad de populares que el promedio (20 %), y los otros dos se parecen al promedio. En las proyecciones con PCA, ICA y t-SNE (`images/proyecciones.png`) los segmentos se ven parcialmente separados, mientras que los populares se reparten por toda la nube. La segmentación describe tipos de canciones; no predice popularidad.

## 10. Sesgos, límites y consideraciones éticas

- El dataset tiene 1.000 canciones por género, una proporción que no es la del catálogo real. Los resultados describen este conjunto.
- La popularidad es una medición en un momento y depende de los algoritmos de recomendación de la plataforma. El modelo aprende en parte lo que la plataforma ya promueve.
- El género pesa mucho en la predicción. Usar el modelo sin cuidado puede reforzar a los géneros ya populares y dejar fuera a los de nicho. Se audita el desempeño por género y por grupos de canciones (con y sin contenido explícito, solistas y colaboraciones, con y sin marca de versión).
- Con artistas nuevos el desempeño es menor que con el catálogo conocido. No se puede prometer en un lanzamiento el nivel de acierto medido en el escenario A.
- Las canciones con popularidad 0 quedaron fuera.
- La separación por artista usa solo el artista principal. Un artista que aparece como colaborador puede estar en dos particiones. Unir a todos los colaboradores deja un grupo gigante (40,5 % de las canciones), por eso no se hizo.
- No hay validación temporal, así que los resultados no demuestran predicción del éxito de lanzamientos futuros.
- El dataset no tiene datos de usuarios. Aun así, el modelo no debe usarse para decisiones sobre personas, como contratos o pagos a artistas.

Desempeño por grupo en el Test del escenario B (sección 17.6):

| Grupo | Canciones | % popular real | % marcadas populares | Recall | Precision | PR-AUC |
|---|---|---|---|---|---|---|
| Contenido explícito: no | 15.521 | 18,5 | 29,0 | 0,820 | 0,524 | 0,707 |
| Contenido explícito: sí | 1.369 | 33,6 | 50,8 | 0,885 | 0,585 | 0,722 |
| Canción solista | 12.641 | 18,9 | 28,9 | 0,830 | 0,544 | 0,704 |
| Colaboración entre artistas | 4.249 | 22,2 | 36,2 | 0,825 | 0,506 | 0,726 |
| Una etiqueta de género | 14.438 | 16,3 | 25,6 | 0,794 | 0,506 | 0,682 |
| Varias etiquetas de género | 2.452 | 40,2 | 61,3 | 0,912 | 0,599 | 0,766 |
| Título sin marca de versión | 15.689 | 20,1 | 31,1 | 0,829 | 0,535 | 0,716 |
| Título con marca de versión | 1.201 | 15,6 | 26,4 | 0,824 | 0,486 | 0,586 |

El modelo marca de más en todos los grupos, por el umbral bajo que favorece el Recall, y su tasa de marcado sigue a la tasa real de populares. El grupo más débil es el de títulos con marca de versión (palabras como remix, remaster, live o acoustic). Con artistas nuevos el modelo depende sobre todo del género, así que tiende a favorecer a los géneros con más canciones populares en la muestra. Los grupos de contenido explícito y de títulos con marca de versión tienen unas 1.200 a 1.400 canciones y no tienen intervalos de confianza: sus diferencias son indicativas.

## 11. Conclusiones y recomendaciones

- Para canciones del catálogo conocido el modelo alcanza un F1 de 0,777 y un PR-AUC de 0,855, pero esa cifra se apoya en reconocer al artista y al álbum.
- Para artistas nuevos el resultado es PR-AUC 0,710 (IC 95 % de 0,660 a 0,756) y F1 0,648, medido sin variables de identidad y con particiones por artista. Esa es la cifra que corresponde usar para anticipar canciones nuevas.
- La optimización de hiperparámetros no mostró ganancia: en el escenario A el F1 cambió 0,0001 y en el B el CatBoost optimizado quedó bajo el de por defecto en los tres pliegues (−0,0065 de PR-AUC). Los ensambles aportan menos de 0,005 de PR-AUC, por lo que se eligió el modelo más simple.
- El género es la variable que más aporta, y el audio aporta poco por sí solo. Por subgrupo, el modelo marca de más en todos los grupos y rinde peor con títulos con marca de versión (PR-AUC 0,586).
- Con artistas nuevos, entre el 20 % mejor puntuado hay 64,9 % de canciones populares (azar: 19,8 %). Con el umbral elegido, casi la mitad de las canciones marcadas no son populares.
- Recomendación para el negocio: usar el modelo para priorizar la revisión del 20 % mejor puntuado, acompañado de la revisión humana, y volver a medir cuando haya datos con fecha para validar en el tiempo.

## 12. Cómo reproducir

```
MusicInsight_EFT/
  data/Spotify_Tracks_Dataset.csv
  notebooks/MUSICINSIGHT_AI_EFT.ipynb   # ejecutado en Colab, con salidas
  models/           # modelo_artistas_nuevos.joblib (Extra Trees, escenario B, con su umbral)
  images/           # figuras; images/ejecucion_colab/ tiene las salidas del notebook ejecutado (nombradas c<celda>_<n>)
  tablas/           # 5 CSV de resultados y resultado_final_escenario_B.json
  presentacion/     # PRESENTACION_MUSICINSIGHT_AI_EFT.pdf (14 diapositivas)
  INFORME_TECNICO_MUSICINSIGHT_AI_EFT.docx
  requirements.txt
  README.md
```

El notebook de referencia registra Python 3.11. El modelo exportado utiliza scikit-learn 1.6.1. Otra versión puede asignar artistas distintos a cada partición incluso con la misma semilla. Desde esta carpeta y con un entorno de Python 3.11 activo, ejecutar:

```bash
python -m pip install -r requirements.txt
python -m jupyterlab notebooks/MUSICINSIGHT_AI_EFT.ipynb
```

Seleccionar el kernel del entorno instalado, reiniciarlo y ejecutar todas las celdas en orden con `MODO_RAPIDO_B = False`. En Colab, instalar primero el mismo archivo de dependencias, reiniciar la sesión y poner el CSV en la ruta indicada en la sección 2. Los archivos de referencia corresponden a la ejecución completa guardada en Colab. Comprobar el P80 (54), los tamaños de entrenamiento, validación y prueba de B (51.000, 12.456 y 16.890), y comparar las métricas finales con el JSON en `tablas/`.

## 13. Trabajo del equipo y defensa

El repositorio Git conserva las revisiones del proyecto. El notebook de Colab reúne el código, las figuras y las salidas que el equipo usa como referencia para el informe Markdown y la presentación. La mejora sugerida por el profesor se puede seguir desde la sección 3 del notebook hasta la diapositiva 4.

Para ensayar la defensa individual, consultar [la guía de 10 minutos](presentacion/Guia_defensa.md).
=======
# Machine-learning-examen
>>>>>>> origin/main
