"""SpERT: create_missing_mapping_pure_matching.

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
    "missing_mapping_pure_matching.json"
)


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    mappings = []

    # --------------------------------------------------
    # Missing Errors aus CSV lesen
    # --------------------------------------------------

    with open(
        ENTITY_ERROR_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row["error_type"] != "missing":
                continue

            mapping = {
                "sentence_index": int(
                    row["sentence_index"]
                ),

                "gold_start": int(
                    row["gold_start"]
                ),

                "gold_end": int(
                    row["gold_end"]
                ),

                "gold_type": row[
                    "gold_type"
                ],

                "gold_text": row[
                    "gold_text"
                ]
            }

            mappings.append(mapping)

    # --------------------------------------------------
    # Kontrolle
    # --------------------------------------------------

    if len(mappings) != 185:

        raise ValueError(
            "Erwartet wurden 185 Missing Errors, "
            f"gefunden wurden {len(mappings)}."
        )

    affected_sentences = set()
    too_long = []

    for mapping in mappings:

        affected_sentences.add(
            mapping["sentence_index"]
        )

        length = (
            mapping["gold_end"]
            -
            mapping["gold_start"]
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

    # --------------------------------------------------
    # Ausgabe
    # --------------------------------------------------

    print("========================================")
    print("SpERT Missing Mapping (PURE Matching)")
    print("========================================")
    print()

    print(
        "Missing-Fehler:",
        len(mappings)
    )

    print(
        "Betroffene Sätze:",
        len(affected_sentences)
    )

    print(
        "Gold-Spans > 10 Tokens:",
        len(too_long)
    )

    print()

    if too_long:

        print(
            "Missing-Fälle außerhalb "
            "des SpERT-Kandidatenraums:"
        )

        for item in too_long:
            print(item)

    print()
    print("Gespeichert unter:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
