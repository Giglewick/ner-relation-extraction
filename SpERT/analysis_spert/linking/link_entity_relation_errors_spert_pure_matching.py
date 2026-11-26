"""SpERT: link_entity_relation_errors_spert_pure_matching.

Verknüpft die Entity- und Relationsfehler für die anschließende gemeinsame Auswertung.

Hinweis zur Reproduktion:
    Für die Ausführung werden die im Skript angegebenen Eingabedateien benötigt.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

import csv
from collections import Counter


# --------------------------------------------------
# Dateipfade
# --------------------------------------------------

from pathlib import Path
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
ENTITY_FILE = RESULTS_DIR / "entity_errors_spert_pure_matching.csv"
RELATION_FILE = RESULTS_DIR / "relation_errors_spert.csv"
OUTPUT_FILE = RESULTS_DIR / "relation_entity_link_spert_pure_matching.csv"


# --------------------------------------------------
# Schlüssel für Entities
# --------------------------------------------------

def entity_key(sentence_index, start, end):
    """
    Eindeutiger Schlüssel für ein Entity.

    SpERT verwendet end-exklusive Spans.
    """

    return (
        int(sentence_index),
        int(start),
        int(end)
    )


# --------------------------------------------------
# Entity-Fehler laden
# --------------------------------------------------

def lade_entity_fehler():
    """
    Lädt die Entity-Fehler aus der finalen
    PURE-kompatiblen SpERT-NER-Fehleranalyse.

    Zwei Dictionaries:

    gold_entities:
        Suche über Gold-Spans -> für False Negatives

    pred_entities:
        Suche über vorhergesagte Spans -> für False Positives
    """

    gold_entities = {}
    pred_entities = {}

    with open(
        ENTITY_FILE,
        "r",
        encoding="utf-8"
    ) as datei:

        reader = csv.DictReader(datei)

        for zeile in reader:

            # ------------------------------------------
            # Gold-Entity
            # ------------------------------------------

            if zeile["gold_start"] != "":

                key = entity_key(
                    zeile["sentence_index"],
                    zeile["gold_start"],
                    zeile["gold_end"]
                )

                gold_entities[key] = {
                    "error_type": zeile["error_type"],
                    "text": zeile["gold_text"],
                    "type": zeile["gold_type"],
                    "boundary_detail": zeile["boundary_detail"]
                }

            # ------------------------------------------
            # Vorhergesagte Entity
            # ------------------------------------------

            if zeile["pred_start"] != "":

                key = entity_key(
                    zeile["sentence_index"],
                    zeile["pred_start"],
                    zeile["pred_end"]
                )

                pred_entities[key] = {
                    "error_type": zeile["error_type"],
                    "text": zeile["pred_text"],
                    "type": zeile["pred_type"],
                    "boundary_detail": zeile["boundary_detail"]
                }

    return gold_entities, pred_entities


# --------------------------------------------------
# Hauptkategorie FN
# --------------------------------------------------

def bestimme_fn_hauptursache(
    entity1_fehler,
    entity2_fehler,
    wrong_relation_type
):

    fehler = [
        entity1_fehler,
        entity2_fehler
    ]

    if "missing" in fehler:
        return "missing"

    if "boundary_error" in fehler:
        return "boundary_error"

    if "boundary_and_type_error" in fehler:
        return "boundary_and_type_error"

    if "type_error" in fehler:
        return "type_error"

    if (
        entity1_fehler == "correct"
        and entity2_fehler == "correct"
    ):

        if wrong_relation_type == "yes":
            return "wrong_relation_type"

        return "other_intrinsic_re_error"

    if "not_found" in fehler:
        return "not_found"

    return "other"


# --------------------------------------------------
# Hauptkategorie FP
# --------------------------------------------------

def bestimme_fp_hauptursache(
    entity1_fehler,
    entity2_fehler,
    wrong_relation_type
):

    fehler = [
        entity1_fehler,
        entity2_fehler
    ]

    if "spurious" in fehler:
        return "spurious"

    if "boundary_error" in fehler:
        return "boundary_error"

    if "boundary_and_type_error" in fehler:
        return "boundary_and_type_error"

    if "type_error" in fehler:
        return "type_error"

    if (
        entity1_fehler == "correct"
        and entity2_fehler == "correct"
    ):

        if wrong_relation_type == "yes":
            return "wrong_relation_type"

        return "other_intrinsic_re_error"

    if "not_found" in fehler:
        return "not_found"

    return "other"


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    print(
        "Verknüpfung von SpERT-NER- und Relationsfehlern "
        "wird gestartet."
    )
    print()

    gold_entities, pred_entities = lade_entity_fehler()

    print(
        "Geladene Gold-Entities:",
        len(gold_entities)
    )

    print(
        "Geladene vorhergesagte Entities:",
        len(pred_entities)
    )


    # ==================================================
    # Allgemeine Zähler
    # ==================================================

    relationen_gesamt = 0

    relationen_mit_ner_fehler = 0
    relationen_ohne_ner_fehler = 0


    # ==================================================
    # False Negatives
    # ==================================================

    fn_gesamt = 0
    fn_mit_ner_fehler = 0
    fn_ohne_ner_fehler = 0

    fn_multilabel = Counter()
    fn_hauptursache = Counter()

    fn_entity_error_count = Counter()
    fn_two_error_combinations = Counter()


    # ==================================================
    # False Positives
    # ==================================================

    fp_gesamt = 0
    fp_mit_ner_fehler = 0
    fp_ohne_ner_fehler = 0

    fp_multilabel = Counter()
    fp_hauptursache = Counter()

    fp_entity_error_count = Counter()
    fp_two_error_combinations = Counter()


    # ==================================================
    # Ergebniszeilen
    # ==================================================

    ergebnisse = []


    # ==================================================
    # Relationsdatei einlesen
    # ==================================================

    with open(
        RELATION_FILE,
        "r",
        encoding="utf-8"
    ) as datei:

        reader = csv.DictReader(datei)

        for relation in reader:

            relationen_gesamt += 1

            sentence_index = int(
                relation["sentence_index"]
            )

            relation_error_type = relation[
                "error_type"
            ]

            wrong_relation_type = relation[
                "wrong_relation_type"
            ]


            # --------------------------------------------------
            # Entity-Spans
            # --------------------------------------------------

            entity1_start = int(
                relation["entity1_start"]
            )

            entity1_end = int(
                relation["entity1_end"]
            )

            entity2_start = int(
                relation["entity2_start"]
            )

            entity2_end = int(
                relation["entity2_end"]
            )


            # --------------------------------------------------
            # Schlüssel
            # --------------------------------------------------

            key1 = entity_key(
                sentence_index,
                entity1_start,
                entity1_end
            )

            key2 = entity_key(
                sentence_index,
                entity2_start,
                entity2_end
            )


            # ==================================================
            # FN -> Gold-Entities
            # FP -> vorhergesagte Entities
            # ==================================================

            if relation_error_type == "false_positive":

                entity_lookup = pred_entities
                link_side = "prediction"

            else:

                entity_lookup = gold_entities
                link_side = "gold"


            # --------------------------------------------------
            # Entity 1
            # --------------------------------------------------

            if key1 in entity_lookup:

                entity1_info = entity_lookup[key1]

                entity1_fehler = entity1_info[
                    "error_type"
                ]

                entity1_text = entity1_info[
                    "text"
                ]

            else:

                entity1_fehler = "not_found"

                entity1_text = relation[
                    "entity1_text"
                ]


            # --------------------------------------------------
            # Entity 2
            # --------------------------------------------------

            if key2 in entity_lookup:

                entity2_info = entity_lookup[key2]

                entity2_fehler = entity2_info[
                    "error_type"
                ]

                entity2_text = entity2_info[
                    "text"
                ]

            else:

                entity2_fehler = "not_found"

                entity2_text = relation[
                    "entity2_text"
                ]


            # ==================================================
            # Mindestens ein NER-Fehler?
            # ==================================================

            if (
                entity1_fehler != "correct"
                or entity2_fehler != "correct"
            ):

                ner_error_involved = "yes"

                relationen_mit_ner_fehler += 1

            else:

                ner_error_involved = "no"

                relationen_ohne_ner_fehler += 1


            fn_hauptkategorie = ""
            fp_hauptkategorie = ""


            # ==================================================
            # FALSE NEGATIVE
            # ==================================================

            if relation_error_type == "false_negative":

                fn_gesamt += 1

                if ner_error_involved == "yes":
                    fn_mit_ner_fehler += 1
                else:
                    fn_ohne_ner_fehler += 1


                # ----------------------------------------------
                # 0 / 1 / 2 fehlerhafte Entities
                # ----------------------------------------------

                anzahl_fehlerhafte_entities = sum([
                    entity1_fehler != "correct",
                    entity2_fehler != "correct"
                ])

                fn_entity_error_count[
                    anzahl_fehlerhafte_entities
                ] += 1


                # ----------------------------------------------
                # Kombination bei zwei Fehlern
                # ----------------------------------------------

                if anzahl_fehlerhafte_entities == 2:

                    kombination = tuple(sorted([
                        entity1_fehler,
                        entity2_fehler
                    ]))

                    fn_two_error_combinations[
                        kombination
                    ] += 1


                # ----------------------------------------------
                # Multi-Label
                # ----------------------------------------------

                if (
                    entity1_fehler == "missing"
                    or entity2_fehler == "missing"
                ):
                    fn_multilabel["missing"] += 1

                if (
                    entity1_fehler == "boundary_error"
                    or entity2_fehler == "boundary_error"
                ):
                    fn_multilabel["boundary_error"] += 1

                if (
                    entity1_fehler
                    == "boundary_and_type_error"
                    or entity2_fehler
                    == "boundary_and_type_error"
                ):
                    fn_multilabel[
                        "boundary_and_type_error"
                    ] += 1

                if (
                    entity1_fehler == "type_error"
                    or entity2_fehler == "type_error"
                ):
                    fn_multilabel["type_error"] += 1

                if (
                    entity1_fehler == "not_found"
                    or entity2_fehler == "not_found"
                ):
                    fn_multilabel["not_found"] += 1


                fn_hauptkategorie = (
                    bestimme_fn_hauptursache(
                        entity1_fehler,
                        entity2_fehler,
                        wrong_relation_type
                    )
                )

                fn_hauptursache[
                    fn_hauptkategorie
                ] += 1


            # ==================================================
            # FALSE POSITIVE
            # ==================================================

            if relation_error_type == "false_positive":

                fp_gesamt += 1

                if ner_error_involved == "yes":
                    fp_mit_ner_fehler += 1
                else:
                    fp_ohne_ner_fehler += 1


                # ----------------------------------------------
                # 0 / 1 / 2 fehlerhafte Entities
                # ----------------------------------------------

                anzahl_fehlerhafte_entities = sum([
                    entity1_fehler != "correct",
                    entity2_fehler != "correct"
                ])

                fp_entity_error_count[
                    anzahl_fehlerhafte_entities
                ] += 1


                # ----------------------------------------------
                # Kombination bei zwei Fehlern
                # ----------------------------------------------

                if anzahl_fehlerhafte_entities == 2:

                    kombination = tuple(sorted([
                        entity1_fehler,
                        entity2_fehler
                    ]))

                    fp_two_error_combinations[
                        kombination
                    ] += 1


                # ----------------------------------------------
                # Multi-Label
                # ----------------------------------------------

                if (
                    entity1_fehler == "spurious"
                    or entity2_fehler == "spurious"
                ):
                    fp_multilabel["spurious"] += 1

                if (
                    entity1_fehler == "boundary_error"
                    or entity2_fehler == "boundary_error"
                ):
                    fp_multilabel["boundary_error"] += 1

                if (
                    entity1_fehler
                    == "boundary_and_type_error"
                    or entity2_fehler
                    == "boundary_and_type_error"
                ):
                    fp_multilabel[
                        "boundary_and_type_error"
                    ] += 1

                if (
                    entity1_fehler == "type_error"
                    or entity2_fehler == "type_error"
                ):
                    fp_multilabel["type_error"] += 1

                if (
                    entity1_fehler == "not_found"
                    or entity2_fehler == "not_found"
                ):
                    fp_multilabel["not_found"] += 1


                fp_hauptkategorie = (
                    bestimme_fp_hauptursache(
                        entity1_fehler,
                        entity2_fehler,
                        wrong_relation_type
                    )
                )

                fp_hauptursache[
                    fp_hauptkategorie
                ] += 1


            # ==================================================
            # CSV-Zeile
            # ==================================================

            ergebnisse.append({

                "sentence_index":
                    sentence_index,

                "orig_id":
                    relation["orig_id"],

                "sentence_text":
                    relation["sentence_text"],

                "relation_type":
                    relation["relation_type"],

                "relation_error_type":
                    relation_error_type,

                "wrong_relation_type":
                    wrong_relation_type,

                "link_side":
                    link_side,

                "entity1_start":
                    entity1_start,

                "entity1_end":
                    entity1_end,

                "entity1_text":
                    entity1_text,

                "entity1_error":
                    entity1_fehler,

                "entity2_start":
                    entity2_start,

                "entity2_end":
                    entity2_end,

                "entity2_text":
                    entity2_text,

                "entity2_error":
                    entity2_fehler,

                "ner_error_involved":
                    ner_error_involved,

                "fn_main_cause":
                    fn_hauptkategorie,

                "fp_main_cause":
                    fp_hauptkategorie
            })


    # ==================================================
    # CSV speichern
    # ==================================================

    feldnamen = [
        "sentence_index",
        "orig_id",
        "sentence_text",

        "relation_type",
        "relation_error_type",
        "wrong_relation_type",

        "link_side",

        "entity1_start",
        "entity1_end",
        "entity1_text",
        "entity1_error",

        "entity2_start",
        "entity2_end",
        "entity2_text",
        "entity2_error",

        "ner_error_involved",

        "fn_main_cause",
        "fp_main_cause"
    ]


    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as datei:

        writer = csv.DictWriter(
            datei,
            fieldnames=feldnamen
        )

        writer.writeheader()
        writer.writerows(ergebnisse)


    # ==================================================
    # Ausgabe
    # ==================================================

    print()
    print("---- Alle Relationsfälle ----")

    print(
        "Analysierte Relationsfälle:",
        relationen_gesamt
    )

    print(
        "Relationsfälle mit mindestens einem NER-Fehler:",
        relationen_mit_ner_fehler
    )

    print(
        "Relationsfälle ohne NER-Fehler:",
        relationen_ohne_ner_fehler
    )


    # ==================================================
    # FN
    # ==================================================

    print()
    print("======================================")
    print("FALSE NEGATIVES")
    print("======================================")

    print(
        "False Negatives insgesamt:",
        fn_gesamt
    )

    print(
        "False Negatives mit mindestens einem NER-Fehler:",
        fn_mit_ner_fehler
    )

    print(
        "False Negatives ohne NER-Fehler:",
        fn_ohne_ner_fehler
    )

    if fn_gesamt > 0:

        anteil = (
            fn_mit_ner_fehler
            / fn_gesamt
            * 100
        )

        print(
            "Anteil der FN mit NER-Fehler:",
            round(anteil, 2),
            "%"
        )


    print()
    print("---- Anzahl fehlerhafter Entities bei FN ----")

    print(
        "0 fehlerhafte Entities:",
        fn_entity_error_count[0]
    )

    print(
        "1 fehlerhafte Entity:",
        fn_entity_error_count[1]
    )

    print(
        "2 fehlerhafte Entities:",
        fn_entity_error_count[2]
    )


    print()
    print(
        "---- Kombinationen bei zwei "
        "fehlerhaften Entities (FN) ----"
    )

    for kombination, anzahl in (
        fn_two_error_combinations.most_common()
    ):

        print(
            f"{kombination[0]} + "
            f"{kombination[1]}:",
            anzahl
        )


    print()
    print("---- Beteiligte NER-Fehler bei FN ----")
    print("(Mehrfachnennungen möglich)")

    print(
        "Missing:",
        fn_multilabel["missing"]
    )

    print(
        "Boundary Error:",
        fn_multilabel["boundary_error"]
    )

    print(
        "Boundary + Type Error:",
        fn_multilabel[
            "boundary_and_type_error"
        ]
    )

    print(
        "Type Error:",
        fn_multilabel["type_error"]
    )

    print(
        "Not Found:",
        fn_multilabel["not_found"]
    )


    # ==================================================
    # FP
    # ==================================================

    print()
    print("======================================")
    print("FALSE POSITIVES")
    print("======================================")

    print(
        "False Positives insgesamt:",
        fp_gesamt
    )

    print(
        "False Positives mit mindestens einem NER-Fehler:",
        fp_mit_ner_fehler
    )

    print(
        "False Positives ohne NER-Fehler:",
        fp_ohne_ner_fehler
    )

    if fp_gesamt > 0:

        anteil = (
            fp_mit_ner_fehler
            / fp_gesamt
            * 100
        )

        print(
            "Anteil der FP mit NER-Fehler:",
            round(anteil, 2),
            "%"
        )


    print()
    print("---- Anzahl fehlerhafter Entities bei FP ----")

    print(
        "0 fehlerhafte Entities:",
        fp_entity_error_count[0]
    )

    print(
        "1 fehlerhafte Entity:",
        fp_entity_error_count[1]
    )

    print(
        "2 fehlerhafte Entities:",
        fp_entity_error_count[2]
    )


    print()
    print(
        "---- Kombinationen bei zwei "
        "fehlerhaften Entities (FP) ----"
    )

    for kombination, anzahl in (
        fp_two_error_combinations.most_common()
    ):

        print(
            f"{kombination[0]} + "
            f"{kombination[1]}:",
            anzahl
        )


    print()
    print("---- Beteiligte NER-Fehler bei FP ----")
    print("(Mehrfachnennungen möglich)")

    print(
        "Spurious:",
        fp_multilabel["spurious"]
    )

    print(
        "Boundary Error:",
        fp_multilabel["boundary_error"]
    )

    print(
        "Boundary + Type Error:",
        fp_multilabel[
            "boundary_and_type_error"
        ]
    )

    print(
        "Type Error:",
        fp_multilabel["type_error"]
    )

    print(
        "Not Found:",
        fp_multilabel["not_found"]
    )


    # ==================================================
    # Kontrollen
    # ==================================================

    print()
    print("======================================")
    print("KONTROLLE")
    print("======================================")

    print(
        "Summe FN-Hauptursachen:",
        sum(fn_hauptursache.values())
    )

    print(
        "Erwartete FN:",
        fn_gesamt
    )

    print(
        "Summe FP-Hauptursachen:",
        sum(fp_hauptursache.values())
    )

    print(
        "Erwartete FP:",
        fp_gesamt
    )

    print()

    print(
        "Summe FN aus 0/1/2:",
        sum(fn_entity_error_count.values())
    )

    print(
        "Erwartete FN:",
        fn_gesamt
    )

    print(
        "FN mit 1 oder 2 fehlerhaften Entities:",
        (
            fn_entity_error_count[1]
            + fn_entity_error_count[2]
        )
    )

    print(
        "Erwartete FN mit NER-Fehler:",
        fn_mit_ner_fehler
    )

    print()

    print(
        "Summe FP aus 0/1/2:",
        sum(fp_entity_error_count.values())
    )

    print(
        "Erwartete FP:",
        fp_gesamt
    )

    print(
        "FP mit 1 oder 2 fehlerhaften Entities:",
        (
            fp_entity_error_count[1]
            + fp_entity_error_count[2]
        )
    )

    print(
        "Erwartete FP mit NER-Fehler:",
        fp_mit_ner_fehler
    )

    print()

    print(
        "CSV-Zeilen:",
        len(ergebnisse)
    )

    print()

    print("CSV gespeichert unter:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()