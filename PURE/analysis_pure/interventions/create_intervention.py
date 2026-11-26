"""PURE: create_intervention.

Erstellt Eingabedaten für die Entity-Korrektur im Rahmen der PURE-Intervention.

Hinweis zur Reproduktion:
    Für die Ausführung werden die im Skript angegebenen Eingabedateien benötigt.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

import json
import csv
import sys
import os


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

OUTPUT_DIR = (
    "/home/jovyan/analysis/interventions"
)


# --------------------------------------------------
# Erlaubte Interventionen
# --------------------------------------------------

ERLAUBTE_INTERVENTIONEN = [
    "missing",
    "boundary",
    "type",
    "boundary_and_type",
    "spurious"
]


# --------------------------------------------------
# Fehler aus CSV laden
# --------------------------------------------------

def lade_fehler(intervention):
    """
    Lädt nur die Fehler, die für die gewünschte
    Intervention relevant sind.
    """

    fehler = []

    # Welcher error_type gehört zu welchem Namen?
    mapping = {
        "missing": "missing",
        "boundary": "boundary_error",
        "type": "type_error",
        "boundary_and_type": "boundary_and_type_error",
        "spurious": "spurious"
    }

    gesuchter_fehler = mapping[intervention]

    with open(
        ENTITY_ERROR_FILE,
        "r",
        encoding="utf-8"
    ) as datei:

        reader = csv.DictReader(datei)

        for zeile in reader:

            if zeile["error_type"] == gesuchter_fehler:
                fehler.append(zeile)

    return fehler


# --------------------------------------------------
# Fehler nach Dokument und Satz gruppieren
# --------------------------------------------------

def gruppiere_fehler(fehler):
    """
    Schlüssel:
    (doc_key, sentence_index)

    Wert:
    Liste der Fehler in diesem Satz.
    """

    gruppiert = {}

    for zeile in fehler:

        schluessel = (
            zeile["doc_key"],
            int(zeile["sentence_index"])
        )

        if schluessel not in gruppiert:
            gruppiert[schluessel] = []

        gruppiert[schluessel].append(zeile)

    return gruppiert


# --------------------------------------------------
# Eine Intervention auf einen Satz anwenden
# --------------------------------------------------

def korrigiere_satz(
    predictions,
    fehler_im_satz,
    intervention
):
    """
    Verändert nur die Fehlerart der aktuellen
    Intervention.

    Alle anderen Predictions bleiben unverändert.
    """

    veraenderungen = 0


    # ==================================================
    # MISSING
    # Gold-Entity hinzufügen
    # ==================================================

    if intervention == "missing":

        for fehler in fehler_im_satz:

            neue_entity = [
                int(fehler["gold_start"]),
                int(fehler["gold_end"]),
                fehler["gold_type"]
            ]

            if neue_entity not in predictions:

                predictions.append(
                    neue_entity
                )

                veraenderungen += 1


    # ==================================================
    # BOUNDARY
    # vorhergesagten Span durch Gold-Span ersetzen
    # Typ bleibt gleich
    # ==================================================

    elif intervention == "boundary":

        for fehler in fehler_im_satz:

            alte_entity = [
                int(fehler["pred_start"]),
                int(fehler["pred_end"]),
                fehler["pred_type"]
            ]

            neue_entity = [
                int(fehler["gold_start"]),
                int(fehler["gold_end"]),
                fehler["gold_type"]
            ]

            if alte_entity in predictions:

                index = predictions.index(
                    alte_entity
                )

                predictions[index] = neue_entity

                veraenderungen += 1


    # ==================================================
    # TYPE
    # Span bleibt gleich, Gold-Typ einsetzen
    # ==================================================

    elif intervention == "type":

        for fehler in fehler_im_satz:

            alte_entity = [
                int(fehler["pred_start"]),
                int(fehler["pred_end"]),
                fehler["pred_type"]
            ]

            neue_entity = [
                int(fehler["gold_start"]),
                int(fehler["gold_end"]),
                fehler["gold_type"]
            ]

            if alte_entity in predictions:

                index = predictions.index(
                    alte_entity
                )

                predictions[index] = neue_entity

                veraenderungen += 1


    # ==================================================
    # BOUNDARY + TYPE
    # sowohl Span als auch Typ korrigieren
    # ==================================================

    elif intervention == "boundary_and_type":

        for fehler in fehler_im_satz:

            alte_entity = [
                int(fehler["pred_start"]),
                int(fehler["pred_end"]),
                fehler["pred_type"]
            ]

            neue_entity = [
                int(fehler["gold_start"]),
                int(fehler["gold_end"]),
                fehler["gold_type"]
            ]

            if alte_entity in predictions:

                index = predictions.index(
                    alte_entity
                )

                predictions[index] = neue_entity

                veraenderungen += 1


    # ==================================================
    # SPURIOUS
    # falsche Prediction vollständig entfernen
    # ==================================================

    elif intervention == "spurious":

        for fehler in fehler_im_satz:

            alte_entity = [
                int(fehler["pred_start"]),
                int(fehler["pred_end"]),
                fehler["pred_type"]
            ]

            if alte_entity in predictions:

                predictions.remove(
                    alte_entity
                )

                veraenderungen += 1


    # --------------------------------------------------
    # Doppelte identische Predictions entfernen
    # --------------------------------------------------

    eindeutige_predictions = []

    for entity in predictions:

        if entity not in eindeutige_predictions:
            eindeutige_predictions.append(entity)


    # --------------------------------------------------
    # Nach Span sortieren
    # --------------------------------------------------

    eindeutige_predictions.sort(
        key=lambda x: (
            x[0],
            x[1],
            x[2]
        )
    )

    return eindeutige_predictions, veraenderungen


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    # --------------------------------------------------
    # Prüfen, ob eine Intervention angegeben wurde
    # --------------------------------------------------

    if len(sys.argv) != 2:

        print("Bitte eine Intervention angeben:")
        print(
            "missing, boundary, type, "
            "boundary_and_type oder spurious"
        )

        sys.exit(1)


    intervention = sys.argv[1]


    if intervention not in ERLAUBTE_INTERVENTIONEN:

        print(
            "Unbekannte Intervention:",
            intervention
        )

        sys.exit(1)


    print(
        "Intervention wird erstellt:",
        intervention
    )

    print()


    # --------------------------------------------------
    # Fehler laden
    # --------------------------------------------------

    fehler = lade_fehler(
        intervention
    )

    gruppierte_fehler = gruppiere_fehler(
        fehler
    )

    print(
        "Fehler dieser Kategorie:",
        len(fehler)
    )


    # --------------------------------------------------
    # Ausgabeordner
    # --------------------------------------------------

    intervention_dir = os.path.join(
        OUTPUT_DIR,
        intervention + "_input"
    )

    os.makedirs(
        intervention_dir,
        exist_ok=True
    )

    output_file = os.path.join(
        intervention_dir,
        "ent_pred_test.json"
    )


    dokumente = []

    vorher_predictions = 0
    nachher_predictions = 0
    veraenderungen = 0


    # --------------------------------------------------
    # Originaldatei einlesen
    # --------------------------------------------------

    with open(
        ORIGINAL_ENTITY_FILE,
        "r",
        encoding="utf-8"
    ) as datei:

        for zeile in datei:

            dokument = json.loads(
                zeile
            )

            doc_key = dokument[
                "doc_key"
            ]


            # ------------------------------------------
            # Sätze durchgehen
            # ------------------------------------------

            for satz_index, predictions in enumerate(
                dokument["predicted_ner"]
            ):

                vorher_predictions += len(
                    predictions
                )

                schluessel = (
                    doc_key,
                    satz_index
                )


                # --------------------------------------
                # Nur verändern, wenn in diesem Satz
                # passende Fehler vorhanden sind
                # --------------------------------------

                if schluessel in gruppierte_fehler:

                    neue_predictions, anzahl = (
                        korrigiere_satz(
                            predictions.copy(),
                            gruppierte_fehler[
                                schluessel
                            ],
                            intervention
                        )
                    )

                    dokument[
                        "predicted_ner"
                    ][satz_index] = neue_predictions

                    veraenderungen += anzahl


                nachher_predictions += len(
                    dokument[
                        "predicted_ner"
                    ][satz_index]
                )


            dokumente.append(
                dokument
            )


    # --------------------------------------------------
    # Neue Datei speichern
    # --------------------------------------------------

    with open(
        output_file,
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
        "Durchgeführte Korrekturen:",
        veraenderungen
    )

    print(
        "Predicted Entities nachher:",
        nachher_predictions
    )

    print(
        "Erwartete Korrekturen:",
        len(fehler)
    )


    if veraenderungen == len(fehler):

        print()
        print(
            "Kontrolle erfolgreich:"
            " Alle Fehler dieser Kategorie"
            " wurden bearbeitet."
        )

    else:

        print()
        print(
            "ACHTUNG:"
            " Anzahl der Korrekturen stimmt"
            " nicht mit der Fehleranalyse überein."
        )


    print()
    print(
        "Neue Entity-Datei:"
    )

    print(
        output_file
    )


if __name__ == "__main__":
    main()