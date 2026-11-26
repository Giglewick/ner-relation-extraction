"""SpERT: create_boundary_type_mapping_pure_matching.

Erzeugt die Zuordnung (Mapping) der zu korrigierenden Entities für diese SpERT-Intervention.

Hinweis zur Reproduktion:
    Für die Ausführung werden die im Skript angegebenen Eingabedateien benötigt.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]

import csv
import json


ENTITY_ERROR_FILE = (
    f"{PROJECT_ROOT}/SpERT/analysis_spert/results/"
    "entity_errors_spert_pure_matching.csv"
)

OUTPUT_FILE = (
    f"{PROJECT_ROOT}/SpERT/analysis_spert/interventions/"
    "boundary_type_mapping_pure_matching.json"
)


def main():

    mappings = []

    with open(
        ENTITY_ERROR_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row["error_type"] != "boundary_and_type_error":
                continue

            mapping = {
                "sentence_index": int(row["sentence_index"]),

                "pred_start": int(row["pred_start"]),
                "pred_end": int(row["pred_end"]),
                "pred_type": row["pred_type"],

                "gold_start": int(row["gold_start"]),
                "gold_end": int(row["gold_end"]),
                "gold_type": row["gold_type"],

                "pred_text": row["pred_text"],
                "gold_text": row["gold_text"]
            }

            mappings.append(mapping)

    # --------------------------------------------------
    # Kontrolle
    # --------------------------------------------------

    print(
        "Boundary+Type-Fehler:",
        len(mappings)
    )

    if len(mappings) != 36:
        raise ValueError(
            "Erwartet wurden 36 Boundary+Type Errors, "
            f"gefunden wurden {len(mappings)}."
        )

    affected_sentences = {
        mapping["sentence_index"]
        for mapping in mappings
    }

    too_long = []

    for mapping in mappings:

        length = (
            mapping["gold_end"]
            - mapping["gold_start"]
        )

        if length > 10:

            too_long.append(
                (
                    mapping["sentence_index"],
                    mapping["gold_start"],
                    mapping["gold_end"],
                    length,
                    mapping["gold_text"]
                )
            )

    print(
        "Betroffene Sätze:",
        len(affected_sentences)
    )

    print(
        "Gold-Spans > 10 Tokens:",
        len(too_long)
    )

    if too_long:

        print()
        print(
            "Fälle außerhalb des "
            "SpERT-Kandidatenraums:"
        )

        for item in too_long:
            print(item)

    # --------------------------------------------------
    # Speichern
    # --------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            mappings,
            f,
            indent=2,
            ensure_ascii=False
        )

    print()
    print("Gespeichert unter:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()