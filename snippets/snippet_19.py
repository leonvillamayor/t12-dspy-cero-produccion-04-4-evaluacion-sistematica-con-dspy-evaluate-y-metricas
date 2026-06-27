smoke_set = devset[:10]
canary_set = devset[:50]

# 1) Smoke — solo verificar ejecución
assert evaluate(program, devset=smoke_set, num_threads=4) is not None

# 2) Canary — primera métrica
canary_score = evaluate(program, devset=canary_set, num_threads=8).score
print(f"canary: {canary_score:.3f}")

# 3) Full — solo si canary supera baseline en >1σ
if canary_score > baseline + canary_std:
    full_score = evaluate(program, devset=full_set, num_threads=16).score