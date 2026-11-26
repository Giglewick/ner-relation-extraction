"""PURE: merge_type_predictions.

Führt die gespeicherten PURE-Vorhersagen für die betreffende Intervention zusammen.

Hinweis zur Reproduktion:
    Arbeitet mit gespeicherten Vorhersagen; die Modellinferenz ist hierfür nicht erforderlich.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]

import json
import csv


# --------------------------------------------------
# Dateipfade
# --------------------------------------------------

BASELINE_FILE = (
    f"{PROJECT_ROOT}/PURE/analysis_pure/results/"
    "predictions_pure_baseline.json"
)

TARGETED_FILE = (
    f"{PROJECT_ROOT}/PURE/analysis_pure/results/"
    "predictions_pure_type_targeted.json"
)

ENTITY_ERROR_FILE = (
    f"{PROJECT_ROOT}/PURE/analysis_pure/results/"
    "entity_errors_pure.csv"
)

OUTPUT_FILE = (
    f"{PROJECT_ROOT}/PURE/analysis_pure/results/"
    "predictions_pure_type_fixed.json"
)


# --------------------------------------------------
# JSONL laden
# --------------------------------------------------

def lade_jsonl(pfad):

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
# Spans der Type Errors laden
# --------------------------------------------------

def lade_type_spans():

    type_spans = {}

    with open(
        ENTITY_ERROR_FILE,
        "r",
        encoding="utf-8"
    ) as datei:

        reader = csv.DictReader(datei)

        for zeile in reader:

            if zeile["error_type"] != "type_error":
                continue

            key = (
                zeile["doc_key"],
                int(zeile["sentence_index"])
            )

            span = (
                int(zeile["pred_start"]),
                int(zeile["pred_end"])
            )

            if key not in type_spans:
                type_spans[key] = set()

            type_spans[key].add(span)

    return type_spans


# --------------------------------------------------
# Prüfen, ob Relation korrigierte Type-Entity benutzt
# --------------------------------------------------

def benutzt_type_span(relation, spans):

    entity1 = (
        relation[0],
        relation[1]
    )

    entity2 = (
        relation[2],
        relation[3]
    )

    return (
        entity1 in spans
        or
        entity2 in spans
    )


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    baseline = lade_jsonl(
        BASELINE_FILE
    )

    targeted = lade_jsonl(
        TARGETED_FILE
    )

    type_spans = lade_type_spans()


    entfernt = 0
    targeted_anzahl = 0
    final_anzahl = 0

    ergebnis = []


    for doc_key in baseline:

        baseline_doc = baseline[
            doc_key
        ]

        targeted_doc = targeted[
            doc_key
        ]


        # Targeted-Dokument enthält bereits
        # die korrigierten Entity-Typen.
        neues_doc = targeted_doc

        neue_relations = []


        for satz_index, (
            baseline_rels,
            targeted_rels
        ) in enumerate(
            zip(
                baseline_doc["predicted_relations"],
                targeted_doc["predicted_relations"]
            )
        ):

            key = (
                doc_key,
                satz_index
            )

            korrigierte_spans = (
                type_spans.get(
                    key,
                    set()
                )
            )

            zusammen = []


            # ------------------------------------------
            # Alte Baseline-Relationen behalten,
            # außer ein Argument hatte einen Type Error
            # ------------------------------------------

            for relation in baseline_rels:

                if benutzt_type_span(
                    relation,
                    korrigierte_spans
                ):
                    entfernt += 1
                    continue

                zusammen.append(
                    relation
                )


            # ------------------------------------------
            # Neu berechnete Relations hinzufügen
            # ------------------------------------------

            for relation in targeted_rels:

                targeted_anzahl += 1

                if relation not in zusammen:
                    zusammen.append(
                        relation
                    )


            final_anzahl += len(
                zusammen
            )

            neue_relations.append(
                zusammen
            )


        neues_doc[
            "predicted_relations"
        ] = neue_relations

        ergebnis.append(
            neues_doc
        )


    # --------------------------------------------------
    # Speichern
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


    print("---- Kontrolle ----")

    print(
        "Entfernte Baseline-Relationen:",
        entfernt
    )

    print(
        "Targeted Relations:",
        targeted_anzahl
    )

    print(
        "Finale Relationsvorhersagen:",
        final_anzahl
    )

    print()
    print("Gespeichert unter:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()