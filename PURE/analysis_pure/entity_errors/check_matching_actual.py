import json

INPUT_FILE = "/home/jovyan/PURE/scierc_models/ent-scib-ctx0/ent_pred_test.json"


def spans_ueberlappen(start1, ende1, start2, ende2):
    if ende1 < start2:
        return False
    if ende2 < start1:
        return False
    return True


def ueberlappung_berechnen(start1, ende1, start2, ende2):
    start = max(start1, start2)
    ende = min(ende1, ende2)

    if start > ende:
        return 0

    return ende - start + 1


anzahl_boundary_gold = 0
mehrere_kandidaten = 0
gleichstaende_maximum = 0

beispiele_mehrere = []
beispiele_gleichstand = []


with open(INPUT_FILE, "r", encoding="utf-8") as datei:

    for zeile in datei:

        dokument = json.loads(zeile)

        for satz_index, (gold_satz, pred_satz) in enumerate(
            zip(dokument["ner"], dokument["predicted_ner"])
        ):

            verwendete_gold = set()
            verwendete_predictions = set()

            # ==================================================
            # 1. CORRECT
            # Genau wie im echten Analysecode
            # ==================================================

            for gold_index, gold in enumerate(gold_satz):

                gold_start = gold[0]
                gold_ende = gold[1]
                gold_typ = gold[2]

                for pred_index, pred in enumerate(pred_satz):

                    if pred_index in verwendete_predictions:
                        continue

                    pred_start = pred[0]
                    pred_ende = pred[1]
                    pred_typ = pred[2]

                    if (
                        gold_start == pred_start
                        and gold_ende == pred_ende
                        and gold_typ == pred_typ
                    ):

                        verwendete_gold.add(gold_index)
                        verwendete_predictions.add(pred_index)
                        break

            # ==================================================
            # 2. TYPE ERROR
            # Genau wie im echten Analysecode
            # ==================================================

            for gold_index, gold in enumerate(gold_satz):

                if gold_index in verwendete_gold:
                    continue

                gold_start = gold[0]
                gold_ende = gold[1]
                gold_typ = gold[2]

                for pred_index, pred in enumerate(pred_satz):

                    if pred_index in verwendete_predictions:
                        continue

                    pred_start = pred[0]
                    pred_ende = pred[1]
                    pred_typ = pred[2]

                    if (
                        gold_start == pred_start
                        and gold_ende == pred_ende
                        and gold_typ != pred_typ
                    ):

                        verwendete_gold.add(gold_index)
                        verwendete_predictions.add(pred_index)
                        break

            # ==================================================
            # 3. BOUNDARY MATCHING
            # Jetzt untersuchen wir die tatsächlichen Kandidaten
            # ==================================================

            for gold_index, gold in enumerate(gold_satz):

                if gold_index in verwendete_gold:
                    continue

                gold_start = gold[0]
                gold_ende = gold[1]

                kandidaten = []

                for pred_index, pred in enumerate(pred_satz):

                    if pred_index in verwendete_predictions:
                        continue

                    pred_start = pred[0]
                    pred_ende = pred[1]

                    if spans_ueberlappen(
                        gold_start,
                        gold_ende,
                        pred_start,
                        pred_ende
                    ):

                        ueberlappung = ueberlappung_berechnen(
                            gold_start,
                            gold_ende,
                            pred_start,
                            pred_ende
                        )

                        kandidaten.append(
                            (pred_index, pred, ueberlappung)
                        )

                # Mindestens ein Boundary-Kandidat vorhanden
                if kandidaten:

                    anzahl_boundary_gold += 1

                    # Mehr als ein Kandidat?
                    if len(kandidaten) > 1:

                        mehrere_kandidaten += 1

                        if len(beispiele_mehrere) < 10:
                            beispiele_mehrere.append(
                                (
                                    dokument["doc_key"],
                                    satz_index,
                                    gold,
                                    kandidaten
                                )
                            )

                    # Maximale Überlappung bestimmen
                    maximum = max(
                        kandidat[2]
                        for kandidat in kandidaten
                    )

                    beste = [
                        kandidat
                        for kandidat in kandidaten
                        if kandidat[2] == maximum
                    ]

                    # Mehrere gleich gute beste Kandidaten?
                    if len(beste) > 1:

                        gleichstaende_maximum += 1

                        if len(beispiele_gleichstand) < 10:
                            beispiele_gleichstand.append(
                                (
                                    dokument["doc_key"],
                                    satz_index,
                                    gold,
                                    beste
                                )
                            )

                    # Genau dieselbe Auswahl wie im Analysecode:
                    # Bei gleicher Überlappung bleibt der erste Kandidat.
                    bester_kandidat = beste[0]

                    verwendete_gold.add(gold_index)
                    verwendete_predictions.add(
                        bester_kandidat[0]
                    )


print()
print("=== TATSAECHLICHES BOUNDARY-MATCHING ===")

print(
    "Gold-Entities, die den Boundary-Schritt erreichen und einen Kandidaten haben:",
    anzahl_boundary_gold
)

print(
    "Davon mit mehr als einem verfuegbaren Kandidaten:",
    mehrere_kandidaten
)

print(
    "Davon mit Gleichstand bei der maximalen Token-Ueberlappung:",
    gleichstaende_maximum
)


print()
print("=== Beispiele: mehrere Kandidaten ===")

for beispiel in beispiele_mehrere:
    print(beispiel)


print()
print("=== Beispiele: Gleichstand bei maximaler Ueberlappung ===")

for beispiel in beispiele_gleichstand:
    print(beispiel)
