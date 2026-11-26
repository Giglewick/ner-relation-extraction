import json
from collections import Counter


INPUT_FILE = "/home/jovyan/PURE/scierc_models/ent-scib-ctx0/ent_pred_test.json"


def spans_ueberlappen(start1, ende1, start2, ende2):
    return not (ende1 < start2 or ende2 < start1)


def ueberlappung_berechnen(start1, ende1, start2, ende2):
    start = max(start1, start2)
    ende = min(ende1, ende2)

    if start > ende:
        return 0

    return ende - start + 1


def entity_text_bestimmen(
    satz_tokens,
    satz_start,
    entity_start,
    entity_ende
):
    lokaler_start = entity_start - satz_start
    lokales_ende = entity_ende - satz_start

    return " ".join(
        satz_tokens[lokaler_start:lokales_ende + 1]
    )


def main():

    counts = Counter()

    gold_mit_mehreren_preds = []
    pred_mit_mehreren_golds = []
    tie_faelle = []

    with open(INPUT_FILE, "r", encoding="utf-8") as datei:

        for zeile in datei:

            dokument = json.loads(zeile)

            doc_key = dokument["doc_key"]
            saetze = dokument["sentences"]
            gold_ner = dokument["ner"]
            pred_ner = dokument["predicted_ner"]

            satz_start = 0

            for satz_index, (
                satz_tokens,
                gold_satz,
                pred_satz
            ) in enumerate(
                zip(saetze, gold_ner, pred_ner)
            ):

                sentence_text = " ".join(satz_tokens)

                verwendete_gold = set()
                verwendete_predictions = set()

                # ==========================================
                # 1. EXAKTE CORRECT-MATCHES ENTFERNEN
                # ==========================================

                for gold_index, gold in enumerate(gold_satz):

                    gold_start, gold_ende, gold_typ = gold

                    for pred_index, pred in enumerate(pred_satz):

                        if pred_index in verwendete_predictions:
                            continue

                        pred_start, pred_ende, pred_typ = pred

                        if (
                            gold_start == pred_start
                            and gold_ende == pred_ende
                            and gold_typ == pred_typ
                        ):
                            verwendete_gold.add(gold_index)
                            verwendete_predictions.add(pred_index)
                            break

                # ==========================================
                # 2. TYPE ERRORS ENTFERNEN
                # ==========================================

                for gold_index, gold in enumerate(gold_satz):

                    if gold_index in verwendete_gold:
                        continue

                    gold_start, gold_ende, gold_typ = gold

                    for pred_index, pred in enumerate(pred_satz):

                        if pred_index in verwendete_predictions:
                            continue

                        pred_start, pred_ende, pred_typ = pred

                        if (
                            gold_start == pred_start
                            and gold_ende == pred_ende
                            and gold_typ != pred_typ
                        ):
                            verwendete_gold.add(gold_index)
                            verwendete_predictions.add(pred_index)
                            break

                # ==========================================
                # 3. MEHRDEUTIGE BOUNDARY-FÄLLE PRÜFEN
                # ==========================================

                # ------------------------------------------
                # A) Eine Gold-Entity -> mehrere freie Preds
                # ------------------------------------------

                for gold_index, gold in enumerate(gold_satz):

                    if gold_index in verwendete_gold:
                        continue

                    gold_start, gold_ende, gold_typ = gold

                    kandidaten = []

                    for pred_index, pred in enumerate(pred_satz):

                        if pred_index in verwendete_predictions:
                            continue

                        pred_start, pred_ende, pred_typ = pred

                        if spans_ueberlappen(
                            gold_start,
                            gold_ende,
                            pred_start,
                            pred_ende
                        ):

                            overlap = ueberlappung_berechnen(
                                gold_start,
                                gold_ende,
                                pred_start,
                                pred_ende
                            )

                            kandidaten.append({
                                "pred_index": pred_index,
                                "pred": pred,
                                "overlap": overlap
                            })

                    if len(kandidaten) > 1:

                        counts["gold_multiple_pred"] += 1

                        gold_mit_mehreren_preds.append({
                            "doc_key": doc_key,
                            "sentence_index": satz_index,
                            "sentence_text": sentence_text,
                            "gold": gold,
                            "gold_text": entity_text_bestimmen(
                                satz_tokens,
                                satz_start,
                                gold_start,
                                gold_ende
                            ),
                            "candidates": kandidaten
                        })

                        max_overlap = max(
                            k["overlap"] for k in kandidaten
                        )

                        beste = [
                            k for k in kandidaten
                            if k["overlap"] == max_overlap
                        ]

                        if len(beste) > 1:

                            counts["tie"] += 1

                            tie_faelle.append({
                                "doc_key": doc_key,
                                "sentence_index": satz_index,
                                "sentence_text": sentence_text,
                                "gold": gold,
                                "gold_text": entity_text_bestimmen(
                                    satz_tokens,
                                    satz_start,
                                    gold_start,
                                    gold_ende
                                ),
                                "best_candidates": beste
                            })

                # ------------------------------------------
                # B) Eine freie Prediction -> mehrere Golds
                # ------------------------------------------

                for pred_index, pred in enumerate(pred_satz):

                    if pred_index in verwendete_predictions:
                        continue

                    pred_start, pred_ende, pred_typ = pred

                    kandidaten = []

                    for gold_index, gold in enumerate(gold_satz):

                        if gold_index in verwendete_gold:
                            continue

                        gold_start, gold_ende, gold_typ = gold

                        if spans_ueberlappen(
                            gold_start,
                            gold_ende,
                            pred_start,
                            pred_ende
                        ):

                            overlap = ueberlappung_berechnen(
                                gold_start,
                                gold_ende,
                                pred_start,
                                pred_ende
                            )

                            kandidaten.append({
                                "gold_index": gold_index,
                                "gold": gold,
                                "overlap": overlap
                            })

                    if len(kandidaten) > 1:

                        counts["pred_multiple_gold"] += 1

                        pred_mit_mehreren_golds.append({
                            "doc_key": doc_key,
                            "sentence_index": satz_index,
                            "sentence_text": sentence_text,
                            "pred": pred,
                            "pred_text": entity_text_bestimmen(
                                satz_tokens,
                                satz_start,
                                pred_start,
                                pred_ende
                            ),
                            "candidates": kandidaten
                        })

                satz_start += len(satz_tokens)

    # ==========================================
    # AUSGABE
    # ==========================================

    print()
    print("=== Tatsächlich relevante Boundary-Mehrdeutigkeiten ===")
    print(
        "1 Gold -> mehrere noch freie Predictions:",
        counts["gold_multiple_pred"]
    )
    print(
        "1 Prediction -> mehrere noch freie Gold-Entities:",
        counts["pred_multiple_gold"]
    )
    print(
        "Gleichstand bei maximaler Token-Überlappung:",
        counts["tie"]
    )

    print()
    print("=== Beispiele: 1 Gold -> mehrere Predictions ===")

    for fall in gold_mit_mehreren_preds[:20]:

        print()
        print("Satz:", fall["sentence_text"])
        print(
            "Gold:",
            fall["gold"],
            "|",
            fall["gold_text"]
        )

        for kandidat in fall["candidates"]:

            pred = kandidat["pred"]

            print(
                "  Prediction:",
                pred,
                "| Overlap:",
                kandidat["overlap"]
            )

    print()
    print("=== Beispiele: 1 Prediction -> mehrere Gold-Entities ===")

    for fall in pred_mit_mehreren_golds[:20]:

        print()
        print("Satz:", fall["sentence_text"])
        print(
            "Prediction:",
            fall["pred"],
            "|",
            fall["pred_text"]
        )

        for kandidat in fall["candidates"]:

            print(
                "  Gold:",
                kandidat["gold"],
                "| Overlap:",
                kandidat["overlap"]
            )

    print()
    print("=== Echte Gleichstände ===")

    for fall in tie_faelle[:20]:

        print()
        print("Satz:", fall["sentence_text"])
        print(
            "Gold:",
            fall["gold"],
            "|",
            fall["gold_text"]
        )

        for kandidat in fall["best_candidates"]:

            print(
                "  Kandidat:",
                kandidat["pred"],
                "| Overlap:",
                kandidat["overlap"]
            )


if __name__ == "__main__":
    main()