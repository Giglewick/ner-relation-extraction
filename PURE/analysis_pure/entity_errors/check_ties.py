import json

INPUT_FILE = "/home/jovyan/PURE/scierc_models/ent-scib-ctx0/ent_pred_test.json"


def overlap(gold, pred):
    return not (pred[1] < gold[0] or pred[0] > gold[1])


def overlap_size(gold, pred):
    start = max(gold[0], pred[0])
    end = min(gold[1], pred[1])
    return max(0, end - start + 1)


def error_type(gold, pred):
    if gold[0] == pred[0] and gold[1] == pred[1]:
        if gold[2] == pred[2]:
            return "correct"
        return "type_error"

    if overlap(gold, pred):
        if gold[2] == pred[2]:
            return "boundary_error"
        return "boundary_and_type_error"

    return "no_match"


tie_cases = []


with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        doc = json.loads(line)

        for sent_idx, (gold_sent, pred_sent) in enumerate(
            zip(doc["ner"], doc["predicted_ner"])
        ):

            used_gold = set()
            used_pred = set()

            # 1. Correct
            for gi, gold in enumerate(gold_sent):
                for pi, pred in enumerate(pred_sent):

                    if pi in used_pred:
                        continue

                    if (
                        gold[0] == pred[0]
                        and gold[1] == pred[1]
                        and gold[2] == pred[2]
                    ):
                        used_gold.add(gi)
                        used_pred.add(pi)
                        break

            # 2. Type Error
            for gi, gold in enumerate(gold_sent):

                if gi in used_gold:
                    continue

                for pi, pred in enumerate(pred_sent):

                    if pi in used_pred:
                        continue

                    if (
                        gold[0] == pred[0]
                        and gold[1] == pred[1]
                        and gold[2] != pred[2]
                    ):
                        used_gold.add(gi)
                        used_pred.add(pi)
                        break

            # 3. Boundary
            for gi, gold in enumerate(gold_sent):

                if gi in used_gold:
                    continue

                candidates = []

                for pi, pred in enumerate(pred_sent):

                    if pi in used_pred:
                        continue

                    if overlap(gold, pred):
                        candidates.append(
                            (pi, pred, overlap_size(gold, pred))
                        )

                if not candidates:
                    continue

                maximum = max(x[2] for x in candidates)

                best = [
                    x for x in candidates
                    if x[2] == maximum
                ]

                # Nur echte Gleichstände speichern
                if len(best) > 1:

                    chosen = best[0]

                    alternatives = best[1:]

                    tie_cases.append({
                        "doc": doc["doc_key"],
                        "sentence": sent_idx,
                        "gold": gold,
                        "chosen": chosen,
                        "chosen_error": error_type(
                            gold, chosen[1]
                        ),
                        "alternatives": [
                            (
                                alt,
                                error_type(gold, alt[1])
                            )
                            for alt in alternatives
                        ]
                    })

                # Verhalten des echten Codes:
                # erster Kandidat mit maximaler Überlappung
                chosen = best[0]

                used_gold.add(gi)
                used_pred.add(chosen[0])


print("Anzahl Gleichstaende:", len(tie_cases))
print()

for i, case in enumerate(tie_cases, 1):

    print("================================")
    print("Fall", i)
    print("Dokument:", case["doc"])
    print("Satz:", case["sentence"])
    print("Gold:", case["gold"])

    print()
    print("Vom aktuellen Code gewaehlt:")
    print(case["chosen"])
    print("Fehlerklasse:", case["chosen_error"])

    print()
    print("Alternative(n):")

    for alternative, klasse in case["alternatives"]:
        print(alternative)
        print("Fehlerklasse:", klasse)

    print()
