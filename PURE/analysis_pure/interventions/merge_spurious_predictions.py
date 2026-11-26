"""PURE: merge_spurious_predictions.

Führt die gespeicherten PURE-Vorhersagen für die betreffende Intervention zusammen.

Hinweis zur Reproduktion:
    Arbeitet mit gespeicherten Vorhersagen; die Modellinferenz ist hierfür nicht erforderlich.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]

import json
import csv


BASELINE_FILE = (
    f"{PROJECT_ROOT}/PURE/analysis_pure/results/"
    "predictions_pure_baseline.json"
)

ENTITY_ERROR_FILE = (
    f"{PROJECT_ROOT}/PURE/analysis_pure/results/"
    "entity_errors_pure.csv"
)

SPURIOUS_ENTITY_FILE = (
    f"{PROJECT_ROOT}/PURE/analysis_pure/interventions/"
    "spurious_input/ent_pred_test.json"
)

OUTPUT_FILE = (
    f"{PROJECT_ROOT}/PURE/analysis_pure/results/"
    "predictions_pure_spurious_fixed.json"
)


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


def lade_spurious_spans():

    spurious_spans = {}

    with open(
        ENTITY_ERROR_FILE,
        "r",
        encoding="utf-8"
    ) as datei:

        reader = csv.DictReader(datei)

        for zeile in reader:

            if zeile["error_type"] != "spurious":
                continue

            key = (
                zeile["doc_key"],
                int(zeile["sentence_index"])
            )

            span = (
                int(zeile["pred_start"]),
                int(zeile["pred_end"])
            )

            if key not in spurious_spans:
                spurious_spans[key] = set()

            spurious_spans[key].add(span)

    return spurious_spans


def benutzt_spurious_span(relation, spans):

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


def main():

    baseline = lade_jsonl(
        BASELINE_FILE
    )

    spurious_docs = lade_jsonl(
        SPURIOUS_ENTITY_FILE
    )

    spurious_spans = lade_spurious_spans()


    entfernt = 0
    final_anzahl = 0
    ergebnis = []


    for doc_key in baseline:

        baseline_doc = baseline[
            doc_key
        ]

        # Dieses Dokument enthält bereits
        # die entfernten Spurious Entities
        neues_doc = spurious_docs[
            doc_key
        ]

        neue_relations = []


        for satz_index, baseline_rels in enumerate(
            baseline_doc["predicted_relations"]
        ):

            key = (
                doc_key,
                satz_index
            )

            falsche_spans = (
                spurious_spans.get(
                    key,
                    set()
                )
            )

            behalten = []

            for relation in baseline_rels:

                if benutzt_spurious_span(
                    relation,
                    falsche_spans
                ):
                    entfernt += 1
                    continue

                behalten.append(
                    relation
                )

            final_anzahl += len(
                behalten
            )

            neue_relations.append(
                behalten
            )


        neues_doc[
            "predicted_relations"
        ] = neue_relations

        ergebnis.append(
            neues_doc
        )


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
        "Finale Relationsvorhersagen:",
        final_anzahl
    )

    print()
    print("Gespeichert unter:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
