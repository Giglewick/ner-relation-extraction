"""SpERT: analysis_relation_errors_spert.

Vergleicht Gold-Relationen mit gespeicherten Relationsvorhersagen und schreibt die Fehlerauswertung.

Hinweis zur Reproduktion:
    Für die Ausführung werden die im Skript angegebenen Eingabedateien benötigt.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

import json
import csv


# Pfade relativ zum Abgabeordner: unabhängig von JupyterHub
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
GOLD_FILE = str(PROJECT_ROOT / "SpERT/data/datasets/scierc/scierc_test.json")
PRED_FILE = str(PROJECT_ROOT / "SpERT/data/log/scierc_eval/2026-09-04_15:17:22.959488/predictions_test_epoch_0.json")
OUTPUT_FILE = str(PROJECT_ROOT / "SpERT/analysis_spert/results/relation_errors_spert.csv")

# --------------------------------------------------
# Symmetrische Relationstypen in SciERC
# --------------------------------------------------

SYMMETRIC_RELATIONS = {
    "Compare",
    "Conjunction"
}


# --------------------------------------------------
# Hilfsfunktionen
# --------------------------------------------------

def entity_text(tokens, start, end):
    """
    Text einer Entity.

    SpERT verwendet end-exklusive Spans:
    [start, end)
    """

    return " ".join(
        tokens[start:end]
    )


def relation_zu_span_tuple(
    relation,
    entities
):
    """
    Wandelt eine SpERT-Relation in ein Tupel um:

    (
        head_start,
        head_end,
        tail_start,
        tail_end,
        relation_type
    )

    Bei symmetrischen Relationen wird die Reihenfolge
    genauso normalisiert wie in SpERT:
    Die früher im Satz auftretende Entity steht zuerst.
    """

    head_entity = entities[
        relation["head"]
    ]

    tail_entity = entities[
        relation["tail"]
    ]

    relation_type = relation[
        "type"
    ]


    # --------------------------------------------------
    # Symmetrische Relationen normalisieren
    # --------------------------------------------------

    if (
        relation_type
        in SYMMETRIC_RELATIONS
        and
        tail_entity["start"]
        < head_entity["start"]
    ):

        head_entity, tail_entity = (
            tail_entity,
            head_entity
        )


    return (
        head_entity["start"],
        head_entity["end"],
        tail_entity["start"],
        tail_entity["end"],
        relation_type
    )


def gleiche_argumente(
    relation1,
    relation2
):
    """
    Prüft, ob zwei Relationen dieselben
    Entity-Spans als Argumente haben.

    Relationstyp wird ignoriert.

    Die Richtung bleibt erhalten.
    Symmetrische Relationen wurden vorher
    bereits normalisiert.
    """

    return (
        relation1[0] == relation2[0]
        and
        relation1[1] == relation2[1]
        and
        relation1[2] == relation2[2]
        and
        relation1[3] == relation2[3]
    )


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    # --------------------------------------------------
    # Gold- und Prediction-Datei laden
    # --------------------------------------------------

    with open(
        GOLD_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        gold_data = json.load(f)


    with open(
        PRED_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        pred_data = json.load(f)


    # --------------------------------------------------
    # Grundkontrolle
    # --------------------------------------------------

    if len(gold_data) != len(pred_data):

        raise ValueError(
            "Gold und Predictions haben "
            "unterschiedlich viele Sätze."
        )


    ergebnisse = []


    correct = 0
    false_negative = 0
    false_positive = 0

    wrong_relation_type_fn = 0
    wrong_relation_type_fp = 0


    # --------------------------------------------------
    # Satzweise vergleichen
    # --------------------------------------------------

    for sentence_index, (
        gold_sentence,
        pred_sentence
    ) in enumerate(
        zip(
            gold_data,
            pred_data
        )
    ):

        gold_tokens = gold_sentence[
            "tokens"
        ]

        pred_tokens = pred_sentence[
            "tokens"
        ]


        # --------------------------------------------------
        # Sicherheitskontrolle:
        # Gold und Prediction müssen derselbe Satz sein
        # --------------------------------------------------

        if gold_tokens != pred_tokens:

            raise ValueError(
                "Token-Unterschied bei Satz "
                + str(sentence_index)
            )


        tokens = gold_tokens


        gold_entities = gold_sentence[
            "entities"
        ]

        pred_entities = pred_sentence[
            "entities"
        ]


        # --------------------------------------------------
        # Relationen in vergleichbare Tupel umwandeln
        # --------------------------------------------------

        gold_relations = [
            relation_zu_span_tuple(
                relation,
                gold_entities
            )
            for relation
            in gold_sentence["relations"]
        ]


        pred_relations = [
            relation_zu_span_tuple(
                relation,
                pred_entities
            )
            for relation
            in pred_sentence["relations"]
        ]


        # ==================================================
        # 1. GOLD-RELATIONEN
        #
        # Entweder:
        # - correct
        # - false_negative
        # ==================================================

        for gold_relation in gold_relations:

            head_start = gold_relation[0]
            head_end = gold_relation[1]

            tail_start = gold_relation[2]
            tail_end = gold_relation[3]

            relation_type = gold_relation[4]


            # --------------------------------------------------
            # Exakte Relation gefunden
            # --------------------------------------------------

            if gold_relation in pred_relations:

                correct += 1

                error_type = "correct"

                wrong_type = ""

                other_relation_type = ""


            # --------------------------------------------------
            # Relation fehlt
            # --------------------------------------------------

            else:

                false_negative += 1

                error_type = "false_negative"

                wrong_type = "no"

                other_relation_type = ""


                # ----------------------------------------------
                # Prüfen:
                # gleiche Argumente,
                # aber anderer Relationstyp?
                # ----------------------------------------------

                for pred_relation in pred_relations:

                    if (
                        gleiche_argumente(
                            gold_relation,
                            pred_relation
                        )
                        and
                        gold_relation[4]
                        != pred_relation[4]
                    ):

                        wrong_type = "yes"

                        other_relation_type = (
                            pred_relation[4]
                        )

                        wrong_relation_type_fn += 1

                        break


            # --------------------------------------------------
            # Ergebniszeile speichern
            # --------------------------------------------------

            ergebnisse.append({

                "sentence_index":
                    sentence_index,

                "orig_id":
                    gold_sentence.get(
                        "orig_id",
                        ""
                    ),

                "sentence_text":
                    " ".join(tokens),

                "entity1_start":
                    head_start,

                "entity1_end":
                    head_end,

                "entity1_text":
                    entity_text(
                        tokens,
                        head_start,
                        head_end
                    ),

                "entity2_start":
                    tail_start,

                "entity2_end":
                    tail_end,

                "entity2_text":
                    entity_text(
                        tokens,
                        tail_start,
                        tail_end
                    ),

                "relation_type":
                    relation_type,

                "error_type":
                    error_type,

                "wrong_relation_type":
                    wrong_type,

                "other_relation_type":
                    other_relation_type
            })


        # ==================================================
        # 2. PREDICTED RELATIONS
        #
        # Nur Relationen erfassen,
        # die nicht exakt im Gold vorkommen.
        # Diese sind false_positive.
        # ==================================================

        for pred_relation in pred_relations:

            if pred_relation in gold_relations:
                continue


            false_positive += 1


            head_start = pred_relation[0]
            head_end = pred_relation[1]

            tail_start = pred_relation[2]
            tail_end = pred_relation[3]

            relation_type = pred_relation[4]


            wrong_type = "no"

            other_relation_type = ""


            # --------------------------------------------------
            # Prüfen:
            # gleiche Argumente,
            # aber anderer Gold-Relationstyp?
            # --------------------------------------------------

            for gold_relation in gold_relations:

                if (
                    gleiche_argumente(
                        pred_relation,
                        gold_relation
                    )
                    and
                    pred_relation[4]
                    != gold_relation[4]
                ):

                    wrong_type = "yes"

                    other_relation_type = (
                        gold_relation[4]
                    )

                    wrong_relation_type_fp += 1

                    break


            # --------------------------------------------------
            # Ergebniszeile speichern
            # --------------------------------------------------

            ergebnisse.append({

                "sentence_index":
                    sentence_index,

                "orig_id":
                    gold_sentence.get(
                        "orig_id",
                        ""
                    ),

                "sentence_text":
                    " ".join(tokens),

                "entity1_start":
                    head_start,

                "entity1_end":
                    head_end,

                "entity1_text":
                    entity_text(
                        tokens,
                        head_start,
                        head_end
                    ),

                "entity2_start":
                    tail_start,

                "entity2_end":
                    tail_end,

                "entity2_text":
                    entity_text(
                        tokens,
                        tail_start,
                        tail_end
                    ),

                "relation_type":
                    relation_type,

                "error_type":
                    "false_positive",

                "wrong_relation_type":
                    wrong_type,

                "other_relation_type":
                    other_relation_type
            })


    # --------------------------------------------------
    # CSV speichern
    # --------------------------------------------------

    fieldnames = [
        "sentence_index",
        "orig_id",
        "sentence_text",
        "entity1_start",
        "entity1_end",
        "entity1_text",
        "entity2_start",
        "entity2_end",
        "entity2_text",
        "relation_type",
        "error_type",
        "wrong_relation_type",
        "other_relation_type"
    ]


    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            ergebnisse
        )


    # --------------------------------------------------
    # Kennzahlen berechnen
    # --------------------------------------------------

    n_gold = (
        correct
        + false_negative
    )

    n_pred = (
        correct
        + false_positive
    )


    if n_pred > 0:

        precision = (
            correct
            / n_pred
        )

    else:

        precision = 0


    if n_gold > 0:

        recall = (
            correct
            / n_gold
        )

    else:

        recall = 0


    if (
        precision
        + recall
        > 0
    ):

        f1 = (
            2
            * precision
            * recall
            / (
                precision
                + recall
            )
        )

    else:

        f1 = 0


    # --------------------------------------------------
    # Kontrollausgabe
    # --------------------------------------------------

    print(
        "---- SpERT Relation Error Analysis ----"
    )

    print()

    print(
        "Sätze:",
        len(gold_data)
    )

    print()

    print(
        "Gold Relations:",
        n_gold
    )

    print(
        "Predicted Relations:",
        n_pred
    )

    print()

    print(
        "correct:",
        correct
    )

    print(
        "false_negative:",
        false_negative
    )

    print(
        "false_positive:",
        false_positive
    )

    print()

    print(
        "wrong_relation_type FN:",
        wrong_relation_type_fn
    )

    print(
        "wrong_relation_type FP:",
        wrong_relation_type_fp
    )

    print()

    print(
        "Precision:",
        precision
    )

    print(
        "Recall:",
        recall
    )

    print(
        "F1:",
        f1
    )

    print()

    print(
        "CSV-Zeilen:",
        len(ergebnisse)
    )

    print()

    print(
        "Gespeichert unter:"
    )

    print(
        OUTPUT_FILE
    )


if __name__ == "__main__":
    main()