def evaluate(predict, test):
    labels = sorted({label for _, label in test})
    matrix = {actual: dict.fromkeys(labels, 0) for actual in labels}
    for x, actual in test:
        matrix[actual][predict(x)] += 1
    correct = sum(matrix[label][label] for label in labels)
    return {"accuracy": correct / len(test), "confusion_matrix": matrix}
