"""SpERT: create_type_mapping_pure_matching.

Erzeugt die Zuordnung (Mapping) der zu korrigierenden Entities für diese SpERT-Intervention.

Hinweis zur Reproduktion:
    Für die Ausführung werden die im Skript angegebenen Eingabedateien benötigt.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]

import csv
import json


# --------------------------------------------------
# Dateien
# --------------------------------------------------

ENTITY_ERROR_FILE = (
    f"{PROJECT_ROOT}/SpERT/analysis_spert/results/"
    "entity_errors_spert_pure_matching.csv"
)

OUTPUT_FILE = (
    f"{PROJECT_ROOT}/SpERT/analysis_spert/interventions/"
    "type_mapping_pure_matching.json"
)


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    mappings = []

    with open(
        ENTITY_ERROR_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row["error_type"] != "type_error":
                continue

            mapping = {
                "sentence_index": int(
                    row["sentence_index"]
                ),

                "start": int(
                    row["gold_start"]
                ),

                "end": int(
                    row["gold_end"]
                ),

                "pred_type": row[
                    "pred_type"
                ],

                "gold_type": row[
                    "gold_type"
                ],

                "text": row[
                    "gold_text"
                ]
            }

            mappings.append(mapping)

    # --------------------------------------------------
    # Kontrolle
    # --------------------------------------------------

    affected_sentences = {
        mapping["sentence_index"]
        for mapping in mappings
    }

    print("Type-Fehler:", len(mappings))

    print(
        "Betroffene Sätze:",
        len(affected_sentences)
    )

    if len(mappings) != 181:

        raise ValueError(
            "Erwartet wurden 181 Type Errors, "
            f"gefunden wurden {len(mappings)}."
        )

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