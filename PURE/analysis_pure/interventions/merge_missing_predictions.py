"""PURE: merge_missing_predictions.

Führt die gespeicherten PURE-Vorhersagen für die betreffende Intervention zusammen.

Hinweis zur Reproduktion:
    Arbeitet mit gespeicherten Vorhersagen; die Modellinferenz ist hierfür nicht erforderlich.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]

import json


# --------------------------------------------------
# Dateipfade
# --------------------------------------------------

BASELINE_FILE = (
    f"{PROJECT_ROOT}/PURE/analysis_pure/results/"
    "predictions_pure_baseline.json"
)

TARGETED_FILE = (
    f"{PROJECT_ROOT}/PURE/analysis_pure/results/"
    "predictions_pure_missing_targeted.json"
)

OUTPUT_FILE = (
    f"{PROJECT_ROOT}/PURE/analysis_pure/results/"
    "predictions_pure_missing_fixed.json"
)


# --------------------------------------------------
# JSONL-Datei laden
# --------------------------------------------------

def lade_datei(pfad):

    dokumente = {}

    with open(
        pfad,
        "r",
        encoding="utf-8"
    ) as datei:

        for zeile in datei:

            dokument = json.loads(zeile)

            dokumente[
                dokument["doc_key"]
            ] = dokument

    return dokumente


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    print("Missing-Predictions werden zusammengeführt.")
    print()

    baseline = lade_datei(
        BASELINE_FILE
    )

    targeted = lade_datei(
        TARGETED_FILE
    )

    print(
        "Baseline-Dokumente:",
        len(baseline)
    )

    print(
        "Targeted-Dokumente:",
        len(targeted)
    )


    neue_relationen = 0
    baseline_relationen = 0

    ergebnis = []


    # --------------------------------------------------
    # Dokumente zusammenführen
    # --------------------------------------------------

    for doc_key in baseline:

        baseline_doc = baseline[
            doc_key
        ]

        targeted_doc = targeted[
            doc_key
        ]


        # Wir verwenden das Targeted-Dokument,
        # weil dort bereits die Missing Entities
        # in predicted_ner enthalten sind.
        neues_doc = targeted_doc


        neue_predicted_relations = []


        # --------------------------------------------------
        # Satz für Satz
        # --------------------------------------------------

        for baseline_rels, targeted_rels in zip(
            baseline_doc["predicted_relations"],
            targeted_doc["predicted_relations"]
        ):

            baseline_relationen += len(
                baseline_rels
            )

            neue_relationen += len(
                targeted_rels
            )


            # ----------------------------------------------
            # Baseline Relations behalten
            # ----------------------------------------------

            zusammen = []

            for relation in baseline_rels:

                zusammen.append(
                    relation
                )


            # ----------------------------------------------
            # Neue Targeted Relations hinzufügen
            # ----------------------------------------------

            for relation in targeted_rels:

                if relation not in zusammen:

                    zusammen.append(
                        relation
                    )


            neue_predicted_relations.append(
                zusammen
            )


        neues_doc[
            "predicted_relations"
        ] = neue_predicted_relations


        ergebnis.append(
            neues_doc
        )


    # --------------------------------------------------
    # Datei speichern
    # --------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as datei:

        for dokument in ergebnis:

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
        "Baseline vorhergesagte Relationen:",
        baseline_relationen
    )

    print(
        "Targeted vorhergesagte Relationen:",
        neue_relationen
    )

    print(
        "Dokumente im Ergebnis:",
        len(ergebnis)
    )

    print()
    print("Gespeichert unter:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()