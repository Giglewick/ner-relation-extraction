"""SpERT: create_boundary_mapping_pure_matching.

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
# Dateipfade
# --------------------------------------------------

# Finale NER-Fehleranalyse mit demselben Matching
# wie bei PURE
ENTITY_ERROR_FILE = (
    f"{PROJECT_ROOT}/SpERT/analysis_spert/results/"
    "entity_errors_spert_pure_matching.csv"
)

# Neue Mapping-Datei, damit die alte erhalten bleibt
OUTPUT_FILE = (
    f"{PROJECT_ROOT}/SpERT/analysis_spert/interventions/"
    "boundary_mapping_pure_matching.json"
)


def main():

    mappings = []

    # --------------------------------------------------
    # NER-Fehler laden
    # --------------------------------------------------

    with open(
        ENTITY_ERROR_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            # Nur reine Boundary Errors
            if row["error_type"] != "boundary_error":
                continue

            mapping = {
                "sentence_index": int(
                    row["sentence_index"]
                ),

                "pred_start": int(
                    row["pred_start"]
                ),

                "pred_end": int(
                    row["pred_end"]
                ),

                "pred_type": row[
                    "pred_type"
                ],

                "gold_start": int(
                    row["gold_start"]
                ),

                "gold_end": int(
                    row["gold_end"]
                ),

                "gold_type": row[
                    "gold_type"
                ],

                "pred_text": row[
                    "pred_text"
                ],

                "gold_text": row[
                    "gold_text"
                ],

                "boundary_detail": row[
                    "boundary_detail"
                ]
            }

            mappings.append(mapping)

    # --------------------------------------------------
    # Kontrolle
    # --------------------------------------------------

    print(
        "Boundary mappings:",
        len(mappings)
    )

    if len(mappings) != 84:
        raise ValueError(
            "Erwartet wurden 84 Boundary Errors, "
            f"gefunden wurden {len(mappings)}."
        )

    # --------------------------------------------------
    # Mapping speichern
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

    print()
    print("Erste 5 Mappings:")
    print()

    for mapping in mappings[:5]:

        print(
            "Satz:",
            mapping["sentence_index"]
        )

        print(
            "Pred:",
            mapping["pred_start"],
            mapping["pred_end"],
            mapping["pred_text"],
            mapping["pred_type"]
        )

        print(
            "Gold:",
            mapping["gold_start"],
            mapping["gold_end"],
            mapping["gold_text"],
            mapping["gold_type"]
        )

        print("-" * 50)


if __name__ == "__main__":
    main()