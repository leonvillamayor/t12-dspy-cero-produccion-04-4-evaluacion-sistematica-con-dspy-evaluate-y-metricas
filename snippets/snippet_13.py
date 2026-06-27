def position_robust_judge(a, b, ref):
    s1 = judge(question=q, prediction=a, reference=ref).score
    s2 = judge(question=q, prediction=b, reference=ref).score
    return (int("1" in s1) + int("1" in s2)) / 2