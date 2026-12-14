from training.metrics import classification_report, confusion_matrix


def test_confusion_matrix_layout():
    # rows = actual, cols = predicted -> [[TN, FP], [FN, TP]]
    cm = confusion_matrix([0, 0, 1, 1, 1], [0, 1, 0, 1, 1])
    assert cm.tolist() == [[1, 1], [1, 2]]


def test_report_matches_proposal_formulas():
    r = classification_report([0, 0, 1, 1, 1], [0, 1, 0, 1, 1])
    tp, tn, fp, fn = 2, 1, 1, 1
    assert r["accuracy"] == (tp + tn) / 5
    assert r["precision"] == tp / (tp + fp)          # occupied is positive
    assert r["recall"] == tp / (tp + fn)
    p, rc = r["precision"], r["recall"]
    assert abs(r["f1"] - 2 * p * rc / (p + rc)) < 1e-12
    assert r["per_class"]["vacant"]["support"] == 2


def test_no_predictions_of_a_class_does_not_divide_by_zero():
    r = classification_report([0, 1], [0, 0])
    assert r["precision"] == 0.0 and r["f1"] == 0.0
