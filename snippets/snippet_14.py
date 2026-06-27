import numpy as np
def bootstrap_ci(scores, n=1000, alpha=0.05):
    means = [np.mean(np.random.choice(scores, size=len(scores), replace=True)) for _ in range(n)]
    return np.percentile(means, 100*alpha/2), np.percentile(means, 100*(1-alpha/2))

scores = evaluator(program).scores  # lista de 0/1
ci_low, ci_high = bootstrap_ci(scores)
print(f"accuracy = {np.mean(scores):.3f}  95% CI [{ci_low:.3f}, {ci_high:.3f}]")