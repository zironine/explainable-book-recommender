
import math

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    f1_at_k,
    average_precision,
    ndcg_at_k
)


def test_binary_metrics():

    ranked = ["B1", "B3", "B2", "B4", "B5"]
    relevant = {"B1", "B2", "B4"}

    precision = precision_at_k(ranked, relevant, 5)
    recall = recall_at_k(ranked, relevant, 5)
    f1 = f1_at_k(ranked, relevant, 5)
    ap = average_precision(ranked, relevant)

    print("Precision@5:", precision)
    print("Recall@5:", recall)
    print("F1@5:", f1)
    print("AP:", ap)

    assert math.isclose(precision, 0.6)
    assert math.isclose(recall, 1.0)
    assert math.isclose(f1, 0.75)
    assert math.isclose(ap, 0.8055555556)


def test_graded_ndcg():

    ranked = ["B1", "B2", "B3", "B4"]

    grades = {
        "B1": 2,
        "B2": 4,
        "B3": 1,
        "B4": 3
    }

    score = ndcg_at_k(ranked, grades, 4)

    print("nDCG@4:", score)

    # Ideal order: B2 (4), B4 (3), B1 (2), B3 (1)
    assert 0 <= score <= 1
    assert score < 1


if __name__ == "__main__":
    test_binary_metrics()
    test_graded_ndcg()

    print("\nAll evaluation tests passed!")
