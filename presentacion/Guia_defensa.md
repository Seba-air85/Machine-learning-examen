# MusicInsight AI · Ensayo de la defensa individual

El equipo dispone de 10 minutos. Esta distribución reserva 30 segundos de margen. Cada integrante debe poder explicar ambos escenarios y contestar preguntas sobre cualquier diapositiva.

| Tiempo acumulado | Diapositivas | Idea que debe quedar clara |
|---|---|---|
| 0:00–1:00 | 1–2 | El equipo de curaduría necesita decidir qué escuchar primero. El modelo ordena las canciones para revisión humana. |
| 1:00–2:30 | 3–4 | Mostrar que las distribuciones de audio se superponen. Explicar cómo se pasa de 114.000 filas a 80.346 canciones elegibles y por qué el P80 vale 54. |
| 2:30–3:45 | 5–6 | Seguir el recorrido desde la preparación hasta la prueba. PR-AUC evalúa el ranking con una clase popular minoritaria. F1 evalúa el balance entre precisión y recall para un umbral elegido en validación. |
| 3:45–5:00 | 7–8 | En A pueden repetirse artistas entre entrenamiento y prueba. Agregar su identidad mejora el PR-AUC con particiones aleatorias y lo empeora al reservar artistas principales. |
| 5:00–7:10 | 9–11 | En B se eligió Extra Trees por su desempeño cercano al Voting y su simplicidad. Detectó 2.766 de 3.338 populares, con 2.429 falsos positivos. Explicar el costo para quien revisa. |
| 7:10–8:10 | 12 | Ward encontró tres perfiles. El grupo de grabaciones en vivo y con más habla tiene 8,8 % de populares. La separación es débil, por lo que los perfiles sirven para explorar el catálogo. |
| 8:10–9:30 | 13–14 | Al revisar el quinto mejor puntuado, 64,9 % de las canciones son populares frente a 19,8 % en la prueba completa. Cerrar con revisión humana, auditoría por género y una futura validación temporal. |

## Preguntas cruzadas para practicar sin leer

- **¿Dónde se aplicó la recomendación del profesor?** En la definición de la etiqueta. Tras agrupar por canción y retener puntajes positivos, el percentil 80 dio 54. Para cubrir el cupo de 16.069 canciones, se ordenó por popularidad descendente y, en los empates, por identificador ascendente.
- **¿Qué diferencia hay entre 54 y 0,2409?** El primero define la etiqueta observada. El segundo es el umbral aplicado a la probabilidad del modelo B, elegido en validación para equilibrar precisión y recall.
- **¿Por qué más de 80 % de recall convive con un F1 de 0,648?** Detectamos 82,9 % de las populares. De todas las marcadas, 53,2 % realmente lo eran. F1 es la media armónica de esas dos tasas.
- **¿Por qué conservar Extra Trees?** La validación cruzada agrupada dio PR-AUC de 0,6254 para Extra Trees y 0,6304 para Voting. La regla previa permitía elegir el modelo más simple dentro de 0,005 del mejor. Test se reservó para la evaluación final.
- **¿Qué cambia al lanzar una canción mañana?** B evalúa artistas principales ausentes del entrenamiento. Un colaborador puede repetirse y el dataset carece de fechas para comprobar el éxito futuro.
- **¿Por qué conservar una canción de nicho con una puntuación baja?** El género pesa mucho y el conjunto asigna el mismo número de filas a cada género. La curaduría humana puede considerar diversidad y auditar qué géneros quedan fuera del tramo priorizado.

En el ensayo, una persona controla el tiempo y otra elige preguntas de una sección distinta a la que expuso cada integrante.
