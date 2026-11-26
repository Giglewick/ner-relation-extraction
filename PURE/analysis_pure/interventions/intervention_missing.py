"""PURE: intervention_missing.

Erstellt Eingabedaten für die Entity-Korrektur im Rahmen der PURE-Intervention.

Hinweis zur Reproduktion:
    Für die Ausführung werden die im Skript angegebenen Eingabedateien benötigt.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

import json
import csv


# --------------------------------------------------
# Dateipfade
# --------------------------------------------------

ORIGINAL_ENTITY_FILE = (
    "/home/jovyan/PURE/scierc_models/"
    "ent-scib-ctx0/ent_pred_test.json"
)

ENTITY_ERROR_FILE = (
    "/home/jovyan/analysis/results/"
    "entity_errors_pure.csv"
)

OUTPUT_FILE = (
    "/home/jovyan/analysis/interventions/"
    "ent_pred_test_missing_fixed.json"
)


# --------------------------------------------------
# Missing Entities aus der CSV laden
# --------------------------------------------------

def lade_missing_entities():
    """
    Lädt alle Entities, die in unserer Fehleranalyse
    als 'missing' klassifiziert wurden.

    Schlüssel:
    (doc_key, sentence_index)

    Wert:
    Liste der fehlenden Gold-Entities.
    """

    missing_entities = {}

    with open(
        ENTITY_ERROR_FILE,
        "r",
        encoding="utf-8"
    ) as datei:

        reader = csv.DictReader(datei)

        for zeile in reader:

            if zeile["error_type"] != "missing":
                continue

            schluessel = (
                zeile["doc_key"],
                int(zeile["sentence_index"])
            )

            entity = [
                int(zeile["gold_start"]),
                int(zeile["gold_end"]),
                zeile["gold_type"]
            ]

            if schluessel not in missing_entities:
                missing_entities[schluessel] = []

            missing_entities[
                schluessel
            ].append(entity)

    return missing_entities


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    print("Missing-Intervention wird gestartet.")
    print()

    missing_entities = lade_missing_entities()

    anzahl_missing = sum(
        len(entities)
        for entities in missing_entities.values()
    )

    print(
        "Missing Entities aus CSV geladen:",
        anzahl_missing
    )


    dokumente = []

    vorher_predictions = 0
    nachher_predictions = 0
    hinzugefuegt = 0


    # --------------------------------------------------
    # Originale Entity-Datei einlesen
    # --------------------------------------------------

    with open(
        ORIGINAL_ENTITY_FILE,
        "r",
        encoding="utf-8"
    ) as datei:

        for zeile in datei:

            dokument = json.loads(zeile)

            doc_key = dokument["doc_key"]

            predicted_ner = dokument[
                "predicted_ner"
            ]


            # --------------------------------------------------
            # Satz für Satz durchgehen
            # --------------------------------------------------

            for satz_index, predictions in enumerate(
                predicted_ner
            ):

                vorher_predictions += len(
                    predictions
                )

                schluessel = (
                    doc_key,
                    satz_index
                )


                # --------------------------------------------------
                # Fehlende Gold-Entities ergänzen
                # --------------------------------------------------

                if schluessel in missing_entities:

                    for entity in missing_entities[
                        schluessel
                    ]:

                        # Sicherheitsprüfung:
                        # Nicht doppelt hinzufügen.
                        if entity not in predictions:

                            predictions.append(entity)

                            hinzugefuegt += 1


                # Sortieren macht die Datei übersichtlicher.
                predictions.sort(
                    key=lambda x: (
                        x[0],
                        x[1],
                        x[2]
                    )
                )

                nachher_predictions += len(
                    predictions
                )


            dokumente.append(dokument)


    # --------------------------------------------------
    # Neue JSONL-Datei speichern
    # --------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as datei:

        for dokument in dokumente:

            json.dump(
                dokument,
                datei,
                ensure_ascii=False
            )

            datei.write("\n")


    # --------------------------------------------------
    # Kontrolle
    # --------------------------------------------------

    print()
    print("---- Kontrolle ----")

    print(
        "Predicted Entities vorher:",
        vorher_predictions
    )

    print(
        "Missing Entities hinzugefügt:",
        hinzugefuegt
    )

    print(
        "Predicted Entities nachher:",
        nachher_predictions
    )

    print(
        "Erwartete Anzahl nachher:",
        vorher_predictions + hinzugefuegt
    )

    print()

    if hinzugefuegt == anzahl_missing:
        print(
            "Kontrolle erfolgreich:"
            " Alle Missing Entities wurden ergänzt."
        )
    else:
        print(
            "ACHTUNG:"
            " Anzahl der ergänzten Entities stimmt"
            " nicht mit der Fehleranalyse überein."
        )

    print()
    print("Neue Datei gespeichert unter:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()