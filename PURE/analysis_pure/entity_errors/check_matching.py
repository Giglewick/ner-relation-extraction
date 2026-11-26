import json

INPUT_FILE = "scierc_models/ent-scib-ctx0/ent_pred_test.json"


def overlap(a, b):
    return not (a[1] < b[0] or b[1] < a[0])


def overlap_size(a, b):
    start = max(a[0], b[0])
    end = min(a[1], b[1])
    return max(0, end - start + 1)


gold_multiple_preds = 0
pred_multiple_golds = 0
max_overlap_ties = 0

examples_multiple_preds = []
examples_multiple_golds = []
examples_ties = []


with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        doc = json.loads(line)

        for sent_idx, (gold_sent, pred_sent) in enumerate(
            zip(doc["ner"], doc["predicted_ner"])
        ):

            # Gold-Entity mit mehreren ueberlappenden Predictions
            for gold in gold_sent:

                candidates = [
                    pred
                    for pred in pred_sent
                    if overlap(gold, pred)
                ]

                if len(candidates) > 1:
                    gold_multiple_preds += 1

                    if len(examples_multiple_preds) < 5:
                        examples_multiple_preds.append(
                            (
                                doc["doc_key"],
                                sent_idx,
                                gold,
                                candidates
                            )
                        )

                    # Pruefen, ob mehrere Kandidaten
                    # dieselbe maximale Ueberlappung haben
                    sizes = [
                        overlap_size(gold, pred)
                        for pred in candidates
                    ]

                    maximum = max(sizes)

                    best = [
                        pred
                        for pred, size in zip(candidates, sizes)
                        if size == maximum
                    ]

                    if len(best) > 1:
                        max_overlap_ties += 1

                        if len(examples_ties) < 5:
                            examples_ties.append(
                                (
                                    doc["doc_key"],
                                    sent_idx,
                                    gold,
                                    best,
                                    maximum
                                )
                            )

            # Prediction mit mehreren ueberlappenden Gold-Entities
            for pred in pred_sent:

                candidates = [
                    gold
                    for gold in gold_sent
                    if overlap(gold, pred)
                ]

                if len(candidates) > 1:
                    pred_multiple_golds += 1

                    if len(examples_multiple_golds) < 5:
                        examples_multiple_golds.append(
                            (
                                doc["doc_key"],
                                sent_idx,
                                pred,
                                candidates
                            )
                        )


print()
print("=== ERGEBNIS ===")

print(
    "Gold-Entities mit mehr als einer ueberlappenden Prediction:",
    gold_multiple_preds
)

print(
    "Predictions mit mehr als einer ueberlappenden Gold-Entity:",
    pred_multiple_golds
)

print(
    "Gleichstaende bei maximaler Token-Ueberlappung:",
    max_overlap_ties
)


print()
print("=== Beispiele: Gold -> mehrere Predictions ===")

for x in examples_multiple_preds:
    print(x)


print()
print("=== Beispiele: Prediction -> mehrere Gold-Entities ===")

for x in examples_multiple_golds:
    print(x)


print()
print("=== Beispiele: Gleichstand ===")

for x in examples_ties:
    print(x)
