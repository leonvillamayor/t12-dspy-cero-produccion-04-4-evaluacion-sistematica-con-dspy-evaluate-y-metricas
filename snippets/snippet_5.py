from sklearn.model_selection import train_test_split
train, dev = train_test_split(rows, test_size=200, stratify=[r["category"] for r in rows], random_state=42)