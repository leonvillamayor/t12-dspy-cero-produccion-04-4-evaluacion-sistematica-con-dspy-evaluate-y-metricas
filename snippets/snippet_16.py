# Primera ejecución: ~120s con 200 ejemplos
score_1 = evaluate(program)

# Segunda ejecución: ~2s (todo desde cache en disco)
score_2 = evaluate(program)