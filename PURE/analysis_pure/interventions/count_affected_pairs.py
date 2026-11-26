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


# --------------------------------------------------
# Missing Entities laden
# --------------------------------------------------

def lade_missing_entities():
    """
    Lädt alle Missing Entities.

    Schlüssel:
    (doc_key, sentence_index)

    Wert:
    Menge der fehlenden Entity-Spans.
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

            entity = (
                int(zeile["gold_start"]),
                int(zeile["gold_end"]),
                zeile["gold_type"]
            )

            if schluessel not in missing_entities:
                missing_entities[schluessel] = set()

            missing_entities[
                schluessel
            ].add(entity)

    return missing_entities


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    missing_entities = lade_missing_entities()

    gesamt_paare_baseline = 0
    gesamt_paare_missing = 0

    neue_betroffene_paare = 0

    saetze_mit_missing = 0


    with open(
        ORIGINAL_ENTITY_FILE,
        "r",
        encoding="utf-8"
    ) as datei:

        for zeile in datei:

            dokument = json.loads(zeile)

            doc_key = dokument["doc_key"]

            for satz_index, predictions in enumerate(
                dokument["predicted_ner"]
            ):

                # ------------------------------------------
                # Anzahl Baseline-Paare
                #
                # PURE betrachtet gerichtete Entity-Paare:
                # n * (n - 1)
                # ------------------------------------------

                n_alt = len(predictions)

                baseline_paare = (
                    n_alt * (n_alt - 1)
                )

                gesamt_paare_baseline += (
                    baseline_paare
                )


                schluessel = (
                    doc_key,
                    satz_index
                )


                # ------------------------------------------
                # Gibt es in diesem Satz Missing Entities?
                # ------------------------------------------

                if schluessel not in missing_entities:
                    gesamt_paare_missing += (
                        baseline_paare
                    )
                    continue


                saetze_mit_missing += 1

                missing = missing_entities[
                    schluessel
                ]

                n_missing = len(missing)

                n_neu = n_alt + n_missing


                # ------------------------------------------
                # Paare nach Intervention
                # ------------------------------------------

                neue_anzahl_paare = (
                    n_neu * (n_neu - 1)
                )

                gesamt_paare_missing += (
                    neue_anzahl_paare
                )


                # ------------------------------------------
                # Nur neu entstandene Paare
                #
                # Das sind genau die Paare,
                # an denen mindestens eine
                # Missing Entity beteiligt ist.
                # ------------------------------------------

                neue_betroffene_paare += (
                    neue_anzahl_paare
                    - baseline_paare
                )


    # --------------------------------------------------
    # Ausgabe
    # --------------------------------------------------

    print(
        "Missing Entities insgesamt:",
        sum(
            len(x)
            for x in missing_entities.values()
        )
    )

    print(
        "Sätze mit mindestens einer Missing Entity:",
        saetze_mit_missing
    )

    print()

    print(
        "Baseline Relationspaare:",
        gesamt_paare_baseline
    )

    print(
        "Relationspaare nach Missing-Intervention:",
        gesamt_paare_missing
    )

    print(
        "Neu zu berechnende Paare:",
        neue_betroffene_paare
    )

    print()

    if gesamt_paare_missing > 0:

        anteil = (
            neue_betroffene_paare
            / gesamt_paare_missing
            * 100
        )

        print(
            "Anteil neu zu berechnender Paare:",
            round(anteil, 2),
            "%"
        )


if __name__ == "__main__":
    main()