"""PURE: analysis_entity_errors.

Ermittelt Entity-Fehler durch den Vergleich von Gold-Annotationen und gespeicherten Modellvorhersagen.

Hinweis zur Reproduktion:
    Für die Ausführung werden die im Skript angegebenen Eingabedateien benötigt.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

import json
import csv
from collections import Counter


# Pfade relativ zum Abgabeordner: unabhängig von JupyterHub
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_FILE = str(PROJECT_ROOT / "PURE/scierc_models/ent-scib-ctx0/ent_pred_test.json")
OUTPUT_FILE = str(PROJECT_ROOT / "PURE/analysis_pure/results/entity_errors_pure.csv")

# --------------------------------------------------
# Hilfsfunktion:
# Prüfen, ob sich zwei Entity-Spans überlappen
# --------------------------------------------------

def spans_ueberlappen(start1, ende1, start2, ende2):
    """
    Gibt True zurück, wenn sich zwei Entity-Spans überlappen.
    """

    if ende1 < start2:
        return False

    if ende2 < start1:
        return False

    return True


# --------------------------------------------------
# Hilfsfunktion:
# Größe der Überlappung berechnen
# --------------------------------------------------

def ueberlappung_berechnen(start1, ende1, start2, ende2):
    """
    Berechnet, wie viele Token zwei Spans gemeinsam haben.
    """

    start = max(start1, start2)
    ende = min(ende1, ende2)

    if start > ende:
        return 0

    return ende - start + 1


# --------------------------------------------------
# Hilfsfunktion:
# Text eines Entity-Spans bestimmen
# --------------------------------------------------

def entity_text_bestimmen(
    satz_tokens,
    satz_start,
    entity_start,
    entity_ende
):
    """
    PURE verwendet dokumentweite Token-Indizes.

    Beispiel:
    Der Satz beginnt im Dokument bei Token 34.
    Die Entity liegt bei Token 43 bis 45.

    Dann müssen wir für den Satz rechnen:

    43 - 34 = Position 9
    45 - 34 = Position 11

    So können wir die richtigen Wörter aus dem Satz holen.
    """

    lokaler_start = entity_start - satz_start
    lokales_ende = entity_ende - satz_start

    entity_tokens = satz_tokens[
        lokaler_start : lokales_ende + 1
    ]

    return " ".join(entity_tokens)


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    # Zählt die verschiedenen Fehlerarten
    counts = Counter()

    # Hier speichern wir alle einzelnen Fälle
    ergebnisse = []

    # Allgemeine Zähler
    anzahl_dokumente = 0
    anzahl_gold_entities = 0
    anzahl_pred_entities = 0


    print("Entity-Fehleranalyse wird gestartet.")
    print("Eingabedatei:", INPUT_FILE)
    print()


    # --------------------------------------------------
    # Datei einlesen
    # --------------------------------------------------

    with open(INPUT_FILE, "r", encoding="utf-8") as datei:

        for zeile in datei:

            dokument = json.loads(zeile)

            anzahl_dokumente += 1

            doc_key = dokument["doc_key"]

            # Texte der Sätze
            saetze = dokument["sentences"]

            # Gold-Entities
            gold_ner = dokument["ner"]

            # Vorhergesagte Entities
            pred_ner = dokument["predicted_ner"]


            # --------------------------------------------------
            # PURE zählt Token über das gesamte Dokument hinweg.
            #
            # Deshalb merken wir uns, bei welchem globalen Token
            # der aktuelle Satz beginnt.
            # --------------------------------------------------

            satz_start = 0


            # --------------------------------------------------
            # Dokument Satz für Satz durchgehen
            # --------------------------------------------------

            for satz_index, (
                satz_tokens,
                gold_satz,
                pred_satz
            ) in enumerate(
                zip(saetze, gold_ner, pred_ner)
            ):

                # Der komplette Satz als lesbarer Text
                sentence_text = " ".join(satz_tokens)

                anzahl_gold_entities += len(gold_satz)
                anzahl_pred_entities += len(pred_satz)


                # Speichert bereits zugeordnete Entities
                verwendete_gold = set()
                verwendete_predictions = set()


                # ==================================================
                # 1. CORRECT
                # ==================================================
                #
                # Span UND Typ stimmen exakt.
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

                            counts["correct"] += 1

                            gold_text = entity_text_bestimmen(
                                satz_tokens,
                                satz_start,
                                gold_start,
                                gold_ende
                            )

                            pred_text = entity_text_bestimmen(
                                satz_tokens,
                                satz_start,
                                pred_start,
                                pred_ende
                            )

                            ergebnisse.append({
                                "doc_key": doc_key,
                                "sentence_index": satz_index,
                                "sentence_text": sentence_text,
                                "gold_start": gold_start,
                                "gold_end": gold_ende,
                                "gold_text": gold_text,
                                "gold_type": gold_typ,
                                "pred_start": pred_start,
                                "pred_end": pred_ende,
                                "pred_text": pred_text,
                                "pred_type": pred_typ,
                                "error_type": "correct",
                                "boundary_detail": ""
                            })

                            verwendete_gold.add(gold_index)
                            verwendete_predictions.add(pred_index)

                            break


                # ==================================================
                # 2. TYPE ERROR
                # ==================================================
                #
                # Span stimmt exakt,
                # aber der Entity-Typ ist falsch.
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

                            counts["type_error"] += 1

                            gold_text = entity_text_bestimmen(
                                satz_tokens,
                                satz_start,
                                gold_start,
                                gold_ende
                            )

                            pred_text = entity_text_bestimmen(
                                satz_tokens,
                                satz_start,
                                pred_start,
                                pred_ende
                            )

                            ergebnisse.append({
                                "doc_key": doc_key,
                                "sentence_index": satz_index,
                                "sentence_text": sentence_text,
                                "gold_start": gold_start,
                                "gold_end": gold_ende,
                                "gold_text": gold_text,
                                "gold_type": gold_typ,
                                "pred_start": pred_start,
                                "pred_end": pred_ende,
                                "pred_text": pred_text,
                                "pred_type": pred_typ,
                                "error_type": "type_error",
                                "boundary_detail": ""
                            })

                            verwendete_gold.add(gold_index)
                            verwendete_predictions.add(pred_index)

                            break


                # ==================================================
                # 3. BOUNDARY ERROR
                # ==================================================
                #
                # Es gibt keinen exakten Match.
                #
                # Wir suchen jetzt eine Prediction, die mit der
                # Gold-Entity überlappt.
                #
                # Bei mehreren Kandidaten nehmen wir die Prediction
                # mit der größten Token-Überlappung.
                # ==================================================

                for gold_index, gold in enumerate(gold_satz):

                    if gold_index in verwendete_gold:
                        continue

                    gold_start = gold[0]
                    gold_ende = gold[1]
                    gold_typ = gold[2]

                    beste_prediction = None
                    beste_prediction_index = None
                    groesste_ueberlappung = 0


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

                            if ueberlappung > groesste_ueberlappung:

                                groesste_ueberlappung = ueberlappung
                                beste_prediction = pred
                                beste_prediction_index = pred_index


                    # Eine überlappende Prediction wurde gefunden
                    if beste_prediction is not None:

                        pred_start = beste_prediction[0]
                        pred_ende = beste_prediction[1]
                        pred_typ = beste_prediction[2]

                        gold_text = entity_text_bestimmen(
                            satz_tokens,
                            satz_start,
                            gold_start,
                            gold_ende
                        )

                        pred_text = entity_text_bestimmen(
                            satz_tokens,
                            satz_start,
                            pred_start,
                            pred_ende
                        )


                        # ------------------------------------------
                        # 3a. Reiner Boundary Error
                        #
                        # Span falsch, Typ richtig
                        # ------------------------------------------

                        if gold_typ == pred_typ:

                            counts["boundary_error"] += 1

                            boundary_detail = ""


                            # Linke Grenze falsch
                            if (
                                gold_start != pred_start
                                and gold_ende == pred_ende
                            ):

                                counts["boundary_left"] += 1
                                boundary_detail = "left"


                            # Rechte Grenze falsch
                            elif (
                                gold_start == pred_start
                                and gold_ende != pred_ende
                            ):

                                counts["boundary_right"] += 1
                                boundary_detail = "right"


                            # Beide Grenzen falsch
                            else:

                                counts["boundary_both"] += 1
                                boundary_detail = "both"


                            ergebnisse.append({
                                "doc_key": doc_key,
                                "sentence_index": satz_index,
                                "sentence_text": sentence_text,
                                "gold_start": gold_start,
                                "gold_end": gold_ende,
                                "gold_text": gold_text,
                                "gold_type": gold_typ,
                                "pred_start": pred_start,
                                "pred_end": pred_ende,
                                "pred_text": pred_text,
                                "pred_type": pred_typ,
                                "error_type": "boundary_error",
                                "boundary_detail": boundary_detail
                            })


                        # ------------------------------------------
                        # 3b. Boundary + Type Error
                        #
                        # Span UND Typ falsch
                        # ------------------------------------------

                        else:

                            counts["boundary_and_type_error"] += 1

                            ergebnisse.append({
                                "doc_key": doc_key,
                                "sentence_index": satz_index,
                                "sentence_text": sentence_text,
                                "gold_start": gold_start,
                                "gold_end": gold_ende,
                                "gold_text": gold_text,
                                "gold_type": gold_typ,
                                "pred_start": pred_start,
                                "pred_end": pred_ende,
                                "pred_text": pred_text,
                                "pred_type": pred_typ,
                                "error_type": "boundary_and_type_error",
                                "boundary_detail": ""
                            })


                        verwendete_gold.add(gold_index)
                        verwendete_predictions.add(
                            beste_prediction_index
                        )


                # ==================================================
                # 4. MISSING ENTITY
                # ==================================================
                #
                # Gold-Entity vorhanden,
                # aber keine passende Prediction gefunden.
                # ==================================================

                for gold_index, gold in enumerate(gold_satz):

                    if gold_index not in verwendete_gold:

                        counts["missing"] += 1

                        gold_start = gold[0]
                        gold_ende = gold[1]
                        gold_typ = gold[2]

                        gold_text = entity_text_bestimmen(
                            satz_tokens,
                            satz_start,
                            gold_start,
                            gold_ende
                        )

                        ergebnisse.append({
                            "doc_key": doc_key,
                            "sentence_index": satz_index,
                            "sentence_text": sentence_text,
                            "gold_start": gold_start,
                            "gold_end": gold_ende,
                            "gold_text": gold_text,
                            "gold_type": gold_typ,
                            "pred_start": "",
                            "pred_end": "",
                            "pred_text": "",
                            "pred_type": "",
                            "error_type": "missing",
                            "boundary_detail": ""
                        })


                # ==================================================
                # 5. SPURIOUS ENTITY
                # ==================================================
                #
                # Prediction vorhanden,
                # aber keine Gold-Entity konnte zugeordnet werden.
                # ==================================================

                for pred_index, pred in enumerate(pred_satz):

                    if pred_index not in verwendete_predictions:

                        counts["spurious"] += 1

                        pred_start = pred[0]
                        pred_ende = pred[1]
                        pred_typ = pred[2]

                        pred_text = entity_text_bestimmen(
                            satz_tokens,
                            satz_start,
                            pred_start,
                            pred_ende
                        )

                        ergebnisse.append({
                            "doc_key": doc_key,
                            "sentence_index": satz_index,
                            "sentence_text": sentence_text,
                            "gold_start": "",
                            "gold_end": "",
                            "gold_text": "",
                            "gold_type": "",
                            "pred_start": pred_start,
                            "pred_end": pred_ende,
                            "pred_text": pred_text,
                            "pred_type": pred_typ,
                            "error_type": "spurious",
                            "boundary_detail": ""
                        })


                # --------------------------------------------------
                # Für den nächsten Satz müssen wir wissen,
                # wo dieser im Dokument beginnt.
                #
                # Deshalb erhöhen wir den Offset um die Länge
                # des aktuellen Satzes.
                # --------------------------------------------------

                satz_start += len(satz_tokens)


    # ==================================================
    # Ergebnisse im Terminal ausgeben
    # ==================================================

    print("Datei erfolgreich eingelesen.")
    print("Anzahl Dokumente:", anzahl_dokumente)
    print("Anzahl Gold-Entities:", anzahl_gold_entities)
    print("Anzahl vorhergesagte Entities:", anzahl_pred_entities)

    print()
    print("---- Entity-Fehleranalyse ----")

    print("Correct:", counts["correct"])
    print("Missing:", counts["missing"])
    print("Spurious:", counts["spurious"])
    print("Type Error:", counts["type_error"])
    print("Boundary Error:", counts["boundary_error"])
    print(
        "Boundary + Type Error:",
        counts["boundary_and_type_error"]
    )

    print()
    print("---- Boundary Errors genauer ----")

    print("Linke Grenze falsch:", counts["boundary_left"])
    print("Rechte Grenze falsch:", counts["boundary_right"])
    print("Beide Grenzen falsch:", counts["boundary_both"])


    # ==================================================
    # Kontrollrechnung Gold-Entities
    # ==================================================

    gold_summe = (
        counts["correct"]
        + counts["missing"]
        + counts["type_error"]
        + counts["boundary_error"]
        + counts["boundary_and_type_error"]
    )


    # ==================================================
    # Kontrollrechnung Predictions
    # ==================================================

    pred_summe = (
        counts["correct"]
        + counts["type_error"]
        + counts["boundary_error"]
        + counts["boundary_and_type_error"]
        + counts["spurious"]
    )


    print()
    print("---- Kontrolle ----")

    print("Klassifizierte Gold-Entities:", gold_summe)
    print("Erwartete Gold-Entities:", anzahl_gold_entities)

    print("Klassifizierte Predictions:", pred_summe)
    print("Erwartete Predictions:", anzahl_pred_entities)


    # ==================================================
    # CSV speichern
    # ==================================================

    feldnamen = [
        "doc_key",
        "sentence_index",
        "sentence_text",
        "gold_start",
        "gold_end",
        "gold_text",
        "gold_type",
        "pred_start",
        "pred_end",
        "pred_text",
        "pred_type",
        "error_type",
        "boundary_detail"
    ]


    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_datei:

        writer = csv.DictWriter(
            csv_datei,
            fieldnames=feldnamen
        )

        writer.writeheader()
        writer.writerows(ergebnisse)


    print()
    print("CSV-Datei wurde gespeichert:")
    print(OUTPUT_FILE)

    print("Anzahl Zeilen in der CSV:", len(ergebnisse))


# --------------------------------------------------
# Programm starten
# --------------------------------------------------

if __name__ == "__main__":
    main()