TAXONOMY = {
    "parsing":      lambda pred, gold: pred is None,
    "retrieval":    lambda pred, gold: any(_no_overlap(p, gold.context) for p in pred.citations),
    "reasoning":    lambda pred, gold: pred.answer != gold.answer and pred.context == gold.context,
    "hallucination":lambda pred, gold: pred.answer not in _ground(pred, gold),
}
fails["family"] = fails.apply(lambda r: _classify(r, TAXONOMY), axis=1)
print(fails["family"].value_counts(normalize=True))