"""SpERT: create_spurious_mapping_pure_matching.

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
    "spurious_mapping_pure_matching.json"
)


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    mappings = []

    # --------------------------------------------------
    # Spurious Errors aus CSV lesen
    # --------------------------------------------------

    with open(
        ENTITY_ERROR_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row["error_type"] != "spurious":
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

                "pred_type": row["pred_type"],

                "pred_text": row["pred_text"]
            }

            mappings.append(mapping)

    # --------------------------------------------------
    # Kontrolle
    # --------------------------------------------------

    if len(mappings) != 198:

        raise ValueError(
            "Erwartet wurden 198 Spurious Errors, "
            f"gefunden wurden {len(mappings)}."
        )

    affected_sentences = {
        mapping["sentence_index"]
        for mapping in mappings
    }

    # Doppelte Mappings ausschließen
    unique_mappings = {
        (
            mapping["sentence_index"],
            mapping["pred_start"],
            mapping["pred_end"],
            mapping["pred_type"]
        )
        for mapping in mappings
    }

    if len(unique_mappings) != len(mappings):

        raise ValueError(
            "Es wurden doppelte "
            "Spurious-Mappings gefunden."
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
    print("SpERT Spurious Mapping (PURE Matching)")
    print("========================================")
    print()

    print(
        "Spurious-Fehler:",
        len(mappings)
    )

    print(
        "Betroffene Sätze:",
        len(affected_sentences)
    )

    print(
        "Doppelte Mappings:",
        len(mappings) - len(unique_mappings)
    )

    print()
    print("Gespeichert unter:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
