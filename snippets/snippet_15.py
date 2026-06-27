import dspy

evaluate = dspy.Evaluate(
    devset=devset,
    metric=mi_metrica,
    num_threads=8,           # llamadas concurrentes al LM
    display_progress=True,
    display_table=5,         # muestra las primeras 5 filas
    return_outputs=True,     # devuelve predicciones para análisis
)