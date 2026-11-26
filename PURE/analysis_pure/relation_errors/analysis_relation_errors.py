"""PURE: analysis_relation_errors.

Vergleicht Gold-Relationen mit gespeicherten Relationsvorhersagen und schreibt die Fehlerauswertung.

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
INPUT_FILE = str(PROJECT_ROOT / "PURE/scierc_models/rel-scib-ctx0/predictions.json")
OUTPUT_FILE = str(PROJECT_ROOT / "PURE/analysis_pure/results/relation_errors_pure.csv")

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

    Deshalb rechnen wir die globalen Positionen
    in lokale Positionen innerhalb des Satzes um.
    """

    lokaler_start = entity_start - satz_start
    lokales_ende = entity_ende - satz_start

    entity_tokens = satz_tokens[
        lokaler_start : lokales_ende + 1
    ]

    return " ".join(entity_tokens)


# --------------------------------------------------
# Hilfsfunktion:
# Prüfen, ob zwei Relationen dieselben Argumente haben
# --------------------------------------------------

def gleiche_argumente(relation1, relation2):
    """
    Zwei Relationen haben dieselben Argumente,
    wenn die Spans von Entity 1 und Entity 2
    identisch sind.

    Der Relationstyp wird hier bewusst ignoriert.
    """

    return (
        relation1[0] == relation2[0]
        and relation1[1] == relation2[1]
        and relation1[2] == relation2[2]
        and relation1[3] == relation2[3]
    )


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    counts = Counter()

    ergebnisse = []

    anzahl_dokumente = 0
    anzahl_gold_relationen = 0
    anzahl_pred_relationen = 0

    print("Relation-Fehleranalyse wird gestartet.")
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

            saetze = dokument["sentences"]
            gold_relationen = dokument["relations"]
            pred_relationen = dokument["predicted_relations"]

            # PURE verwendet dokumentweite Token-Indizes.
            satz_start = 0


            # --------------------------------------------------
            # Dokument Satz für Satz durchgehen
            # --------------------------------------------------

            for satz_index, (
                satz_tokens,
                gold_satz,
                pred_satz
            ) in enumerate(
                zip(saetze, gold_relationen, pred_relationen)
            ):

                sentence_text = " ".join(satz_tokens)

                anzahl_gold_relationen += len(gold_satz)
                anzahl_pred_relationen += len(pred_satz)


                # Relationen in Tupel umwandeln
                gold_menge = set(
                    tuple(relation)
                    for relation in gold_satz
                )

                pred_menge = set(
                    tuple(relation)
                    for relation in pred_satz
                )


                # ==================================================
                # 1. CORRECT
                # ==================================================

                korrekte_relationen = gold_menge & pred_menge

                for relation in korrekte_relationen:

                    counts["correct"] += 1

                    entity1_text = entity_text_bestimmen(
                        satz_tokens,
                        satz_start,
                        relation[0],
                        relation[1]
                    )

                    entity2_text = entity_text_bestimmen(
                        satz_tokens,
                        satz_start,
                        relation[2],
                        relation[3]
                    )

                    ergebnisse.append({
                        "doc_key": doc_key,
                        "sentence_index": satz_index,
                        "sentence_text": sentence_text,

                        "entity1_start": relation[0],
                        "entity1_end": relation[1],
                        "entity1_text": entity1_text,

                        "entity2_start": relation[2],
                        "entity2_end": relation[3],
                        "entity2_text": entity2_text,

                        "relation_type": relation[4],
                        "error_type": "correct",

                        "wrong_relation_type": "",
                        "other_relation_type": ""
                    })


                # ==================================================
                # 2. FALSE NEGATIVES
                # ==================================================

                false_negatives = gold_menge - pred_menge

                for relation in false_negatives:

                    counts["false_negative"] += 1

                    entity1_text = entity_text_bestimmen(
                        satz_tokens,
                        satz_start,
                        relation[0],
                        relation[1]
                    )

                    entity2_text = entity_text_bestimmen(
                        satz_tokens,
                        satz_start,
                        relation[2],
                        relation[3]
                    )

                    wrong_relation_type = ""
                    other_relation_type = ""

                    # --------------------------------------------------
                    # Prüfen:
                    # Gibt es eine Prediction mit denselben
                    # Entity-Spans, aber anderem Relationstyp?
                    # --------------------------------------------------

                    for pred in pred_menge:

                        if gleiche_argumente(relation, pred):

                            if relation[4] != pred[4]:

                                wrong_relation_type = "yes"
                                other_relation_type = pred[4]

                                counts["wrong_relation_type"] += 1

                                break


                    ergebnisse.append({
                        "doc_key": doc_key,
                        "sentence_index": satz_index,
                        "sentence_text": sentence_text,

                        "entity1_start": relation[0],
                        "entity1_end": relation[1],
                        "entity1_text": entity1_text,

                        "entity2_start": relation[2],
                        "entity2_end": relation[3],
                        "entity2_text": entity2_text,

                        "relation_type": relation[4],
                        "error_type": "false_negative",

                        "wrong_relation_type": wrong_relation_type,
                        "other_relation_type": other_relation_type
                    })


                # ==================================================
                # 3. FALSE POSITIVES
                # ==================================================

                false_positives = pred_menge - gold_menge

                for relation in false_positives:

                    counts["false_positive"] += 1

                    entity1_text = entity_text_bestimmen(
                        satz_tokens,
                        satz_start,
                        relation[0],
                        relation[1]
                    )

                    entity2_text = entity_text_bestimmen(
                        satz_tokens,
                        satz_start,
                        relation[2],
                        relation[3]
                    )

                    wrong_relation_type = ""
                    other_relation_type = ""

                    # --------------------------------------------------
                    # Prüfen:
                    # Gibt es im Goldstandard dieselben Entity-Spans,
                    # aber mit anderem Relationstyp?
                    # --------------------------------------------------

                    for gold in gold_menge:

                        if gleiche_argumente(relation, gold):

                            if relation[4] != gold[4]:

                                wrong_relation_type = "yes"
                                other_relation_type = gold[4]

                                break


                    ergebnisse.append({
                        "doc_key": doc_key,
                        "sentence_index": satz_index,
                        "sentence_text": sentence_text,

                        "entity1_start": relation[0],
                        "entity1_end": relation[1],
                        "entity1_text": entity1_text,

                        "entity2_start": relation[2],
                        "entity2_end": relation[3],
                        "entity2_text": entity2_text,

                        "relation_type": relation[4],
                        "error_type": "false_positive",

                        "wrong_relation_type": wrong_relation_type,
                        "other_relation_type": other_relation_type
                    })


                # --------------------------------------------------
                # Satz-Offset erhöhen
                # --------------------------------------------------

                satz_start += len(satz_tokens)


    # ==================================================
    # Ergebnisse im Terminal
    # ==================================================

    print("Datei erfolgreich eingelesen.")
    print("Anzahl Dokumente:", anzahl_dokumente)
    print("Gold-Relationen:", anzahl_gold_relationen)
    print("Vorhergesagte Relationen:", anzahl_pred_relationen)

    print()
    print("---- Relation-Fehleranalyse ----")

    print("Correct:", counts["correct"])
    print("False Negatives:", counts["false_negative"])
    print("False Positives:", counts["false_positive"])

    print()
    print(
        "False Negatives mit falschem Relationstyp:",
        counts["wrong_relation_type"]
    )


    # ==================================================
    # Kontrollrechnungen
    # ==================================================

    gold_summe = (
        counts["correct"]
        + counts["false_negative"]
    )

    pred_summe = (
        counts["correct"]
        + counts["false_positive"]
    )

    print()
    print("---- Kontrolle ----")

    print("Klassifizierte Gold-Relationen:", gold_summe)
    print("Erwartete Gold-Relationen:", anzahl_gold_relationen)

    print("Klassifizierte Predictions:", pred_summe)
    print("Erwartete Predictions:", anzahl_pred_relationen)


    # ==================================================
    # CSV speichern
    # ==================================================

    feldnamen = [
        "doc_key",
        "sentence_index",
        "sentence_text",

        "entity1_start",
        "entity1_end",
        "entity1_text",

        "entity2_start",
        "entity2_end",
        "entity2_text",

        "relation_type",
        "error_type",

        "wrong_relation_type",
        "other_relation_type"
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


if __name__ == "__main__":
    main()