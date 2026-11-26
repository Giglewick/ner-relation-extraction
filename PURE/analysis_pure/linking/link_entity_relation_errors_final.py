"""PURE: link_entity_relation_errors_final.

Verknüpft die Entity- und Relationsfehler für die anschließende gemeinsame Auswertung.

Hinweis zur Reproduktion:
    Für die Ausführung werden die im Skript angegebenen Eingabedateien benötigt.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

import csv
from collections import Counter

# final mit zwei Erweiterungen zum original: 
# 0 / 1 / 2 fehlerhafte Entities pro Relationsfehler
# bei 2 fehlerhaften Entities zusätzlich die Kombination der beiden Fehlerarten.
# --------------------------------------------------
# Dateipfade
# --------------------------------------------------

from pathlib import Path
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
ENTITY_FILE = RESULTS_DIR / "entity_errors_pure.csv"
RELATION_FILE = RESULTS_DIR / "relation_errors_pure.csv"
OUTPUT_FILE = RESULTS_DIR / "relation_entity_link_pure.csv"



# --------------------------------------------------
# Entity-Fehler laden
# --------------------------------------------------

def lade_entity_fehler():
    """
    Lädt die Entity-Fehler aus der Entity-CSV.

    Wir bauen zwei Dictionaries:

    1. gold_entities:
       Suche über den Gold-Span.
       Das brauchen wir besonders für False Negatives.

    2. pred_entities:
       Suche über den vorhergesagten Span.
       Das brauchen wir besonders für False Positives.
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

            # --------------------------------------------------
            # Gold-Entity speichern
            # --------------------------------------------------

            if zeile["gold_start"] != "":

                gold_schluessel = (
                    zeile["doc_key"],
                    int(zeile["gold_start"]),
                    int(zeile["gold_end"])
                )

                gold_entities[gold_schluessel] = {
                    "error_type": zeile["error_type"],
                    "text": zeile["gold_text"],
                    "type": zeile["gold_type"],
                    "boundary_detail": zeile["boundary_detail"]
                }


            # --------------------------------------------------
            # Vorhergesagte Entity speichern
            # --------------------------------------------------

            if zeile["pred_start"] != "":

                pred_schluessel = (
                    zeile["doc_key"],
                    int(zeile["pred_start"]),
                    int(zeile["pred_end"])
                )

                pred_entities[pred_schluessel] = {
                    "error_type": zeile["error_type"],
                    "text": zeile["pred_text"],
                    "type": zeile["pred_type"],
                    "boundary_detail": zeile["boundary_detail"]
                }

    return gold_entities, pred_entities


# --------------------------------------------------
# Hauptkategorie für False Negative bestimmen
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

    return "other"


# --------------------------------------------------
# Hauptkategorie für False Positive bestimmen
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
        "Verknüpfung von Entity- und Relation-Fehlern wird gestartet."
    )
    print()


    # --------------------------------------------------
    # Entity-Informationen laden
    # --------------------------------------------------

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
    # False-Negative-Zähler
    # ==================================================

    fn_gesamt = 0
    fn_mit_ner_fehler = 0
    fn_ohne_ner_fehler = 0

    fn_multilabel = Counter()
    fn_hauptursache = Counter()

    # NEU:
    # Anzahl fehlerhafter Entity-Argumente pro Relation
    fn_entity_error_count = Counter()

    # NEU:
    # Kombinationen, wenn beide Entities fehlerhaft sind
    fn_two_error_combinations = Counter()


    # ==================================================
    # False-Positive-Zähler
    # ==================================================

    fp_gesamt = 0
    fp_mit_ner_fehler = 0
    fp_ohne_ner_fehler = 0

    fp_multilabel = Counter()
    fp_hauptursache = Counter()

    # NEU
    fp_entity_error_count = Counter()

    # NEU
    fp_two_error_combinations = Counter()


    # --------------------------------------------------
    # Ergebniszeilen für neue CSV
    # --------------------------------------------------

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

            doc_key = relation["doc_key"]

            relation_error_type = relation[
                "error_type"
            ]

            wrong_relation_type = relation[
                "wrong_relation_type"
            ]


            # --------------------------------------------------
            # Spans der beiden Relationsargumente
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
            # Schlüssel bilden
            # --------------------------------------------------

            schluessel_entity1 = (
                doc_key,
                entity1_start,
                entity1_end
            )

            schluessel_entity2 = (
                doc_key,
                entity2_start,
                entity2_end
            )


            # ==================================================
            # Welche Entity-Seite verwenden wir?
            #
            # False Positive:
            # -> vorhergesagte Entities
            #
            # False Negative / Correct:
            # -> Gold-Entities
            # ==================================================

            if relation_error_type == "false_positive":

                entity_lookup = pred_entities
                link_side = "prediction"

            else:

                entity_lookup = gold_entities
                link_side = "gold"


            # --------------------------------------------------
            # Entity 1 nachschlagen
            # --------------------------------------------------

            if schluessel_entity1 in entity_lookup:

                entity1_info = entity_lookup[
                    schluessel_entity1
                ]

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
            # Entity 2 nachschlagen
            # --------------------------------------------------

            if schluessel_entity2 in entity_lookup:

                entity2_info = entity_lookup[
                    schluessel_entity2
                ]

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
            # Allgemein:
            # Ist mindestens eine Entity fehlerhaft?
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


            # ==================================================
            # FALSE NEGATIVE
            # ==================================================

            fn_hauptkategorie = ""

            if relation_error_type == "false_negative":

                fn_gesamt += 1


                # ----------------------------------------------
                # NER-Fehler beteiligt?
                # ----------------------------------------------

                if ner_error_involved == "yes":

                    fn_mit_ner_fehler += 1

                else:

                    fn_ohne_ner_fehler += 1


                # ==============================================
                # NEU:
                # Wie viele der beiden Entities sind fehlerhaft?
                # ==============================================

                anzahl_fehlerhafte_entities = sum([
                    entity1_fehler != "correct",
                    entity2_fehler != "correct"
                ])

                fn_entity_error_count[
                    anzahl_fehlerhafte_entities
                ] += 1


                # ----------------------------------------------
                # NEU:
                # Welche Kombination liegt vor,
                # wenn beide Entities fehlerhaft sind?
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
                # Multi-Label-Auswertung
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

                    fn_multilabel[
                        "boundary_error"
                    ] += 1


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

                    fn_multilabel[
                        "type_error"
                    ] += 1


                # ----------------------------------------------
                # Exklusive Hauptkategorie
                # ----------------------------------------------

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

            fp_hauptkategorie = ""

            if relation_error_type == "false_positive":

                fp_gesamt += 1


                # ----------------------------------------------
                # NER-Fehler beteiligt?
                # ----------------------------------------------

                if ner_error_involved == "yes":

                    fp_mit_ner_fehler += 1

                else:

                    fp_ohne_ner_fehler += 1


                # ==============================================
                # NEU:
                # Wie viele der beiden Entities sind fehlerhaft?
                # ==============================================

                anzahl_fehlerhafte_entities = sum([
                    entity1_fehler != "correct",
                    entity2_fehler != "correct"
                ])

                fp_entity_error_count[
                    anzahl_fehlerhafte_entities
                ] += 1


                # ----------------------------------------------
                # NEU:
                # Kombination bei zwei fehlerhaften Entities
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
                # Multi-Label-Auswertung
                # ----------------------------------------------

                if (
                    entity1_fehler == "spurious"
                    or entity2_fehler == "spurious"
                ):

                    fp_multilabel[
                        "spurious"
                    ] += 1


                if (
                    entity1_fehler == "boundary_error"
                    or entity2_fehler == "boundary_error"
                ):

                    fp_multilabel[
                        "boundary_error"
                    ] += 1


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

                    fp_multilabel[
                        "type_error"
                    ] += 1


                if (
                    entity1_fehler == "not_found"
                    or entity2_fehler == "not_found"
                ):

                    fp_multilabel[
                        "not_found"
                    ] += 1


                # ----------------------------------------------
                # Exklusive Hauptkategorie
                # ----------------------------------------------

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
            # Ergebniszeile speichern
            #
            # WICHTIG:
            # Die Struktur der CSV bleibt unverändert.
            # ==================================================

            ergebnisse.append({

                "doc_key": doc_key,

                "sentence_index": relation[
                    "sentence_index"
                ],

                "relation_type": relation[
                    "relation_type"
                ],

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
        "doc_key",
        "sentence_index",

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
    ) as csv_datei:

        writer = csv.DictWriter(
            csv_datei,
            fieldnames=feldnamen
        )

        writer.writeheader()
        writer.writerows(ergebnisse)


    # ==================================================
    # Allgemeine Ausgabe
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
    # FALSE NEGATIVES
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

        fn_ner_anteil = (
            fn_mit_ner_fehler
            / fn_gesamt
            * 100
        )

        print(
            "Anteil der FN mit NER-Fehler:",
            round(fn_ner_anteil, 2),
            "%"
        )


    # ==================================================
    # NEU:
    # Anzahl fehlerhafter Entities bei FN
    # ==================================================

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


    # --------------------------------------------------
    # FN Multi-Label
    # --------------------------------------------------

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


    # --------------------------------------------------
    # FN Hauptursache
    # --------------------------------------------------

    print()
    print("---- Exklusive Hauptursache der FN ----")

    print(
        "Missing:",
        fn_hauptursache["missing"]
    )

    print(
        "Boundary Error:",
        fn_hauptursache[
            "boundary_error"
        ]
    )

    print(
        "Boundary + Type Error:",
        fn_hauptursache[
            "boundary_and_type_error"
        ]
    )

    print(
        "Type Error:",
        fn_hauptursache[
            "type_error"
        ]
    )

    print(
        "Wrong Relation Type:",
        fn_hauptursache[
            "wrong_relation_type"
        ]
    )

    print(
        "Other Intrinsic RE Error:",
        fn_hauptursache[
            "other_intrinsic_re_error"
        ]
    )

    print(
        "Other:",
        fn_hauptursache["other"]
    )


    # ==================================================
    # FALSE POSITIVES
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

        fp_ner_anteil = (
            fp_mit_ner_fehler
            / fp_gesamt
            * 100
        )

        print(
            "Anteil der FP mit NER-Fehler:",
            round(fp_ner_anteil, 2),
            "%"
        )


    # ==================================================
    # NEU:
    # Anzahl fehlerhafter Entities bei FP
    # ==================================================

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


    # --------------------------------------------------
    # FP Multi-Label
    # --------------------------------------------------

    print()
    print("---- Beteiligte NER-Fehler bei FP ----")
    print("(Mehrfachnennungen möglich)")

    print(
        "Spurious:",
        fp_multilabel[
            "spurious"
        ]
    )

    print(
        "Boundary Error:",
        fp_multilabel[
            "boundary_error"
        ]
    )

    print(
        "Boundary + Type Error:",
        fp_multilabel[
            "boundary_and_type_error"
        ]
    )

    print(
        "Type Error:",
        fp_multilabel[
            "type_error"
        ]
    )

    print(
        "Not Found:",
        fp_multilabel[
            "not_found"
        ]
    )


    # --------------------------------------------------
    # FP Hauptursache
    # --------------------------------------------------

    print()
    print("---- Exklusive Hauptursache der FP ----")

    print(
        "Spurious:",
        fp_hauptursache[
            "spurious"
        ]
    )

    print(
        "Boundary Error:",
        fp_hauptursache[
            "boundary_error"
        ]
    )

    print(
        "Boundary + Type Error:",
        fp_hauptursache[
            "boundary_and_type_error"
        ]
    )

    print(
        "Type Error:",
        fp_hauptursache[
            "type_error"
        ]
    )

    print(
        "Wrong Relation Type:",
        fp_hauptursache[
            "wrong_relation_type"
        ]
    )

    print(
        "Other Intrinsic RE Error:",
        fp_hauptursache[
            "other_intrinsic_re_error"
        ]
    )

    print(
        "Not Found:",
        fp_hauptursache[
            "not_found"
        ]
    )

    print(
        "Other:",
        fp_hauptursache[
            "other"
        ]
    )


    # ==================================================
    # Kontrollen
    # ==================================================

    print()
    print("======================================")
    print("KONTROLLE")
    print("======================================")

    fn_summe = sum(
        fn_hauptursache.values()
    )

    fp_summe = sum(
        fp_hauptursache.values()
    )

    print(
        "Summe FN-Hauptursachen:",
        fn_summe
    )

    print(
        "Erwartete False Negatives:",
        fn_gesamt
    )

    print()

    print(
        "Summe FP-Hauptursachen:",
        fp_summe
    )

    print(
        "Erwartete False Positives:",
        fp_gesamt
    )


    # ==================================================
    # NEU:
    # Kontrolle der 0/1/2-Auswertung
    # ==================================================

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
    print("CSV gespeichert unter:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()