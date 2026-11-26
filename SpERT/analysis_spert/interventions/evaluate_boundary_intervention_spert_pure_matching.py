"""SpERT: evaluate_boundary_intervention_spert_pure_matching.

Berechnet die Evaluationskennzahlen aus bereits gespeicherten Vorhersagen nach dieser SpERT-Intervention.

Hinweis zur Reproduktion:
    Arbeitet mit gespeicherten Vorhersagen; die Modellinferenz ist hierfür nicht erforderlich.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]

import json


GOLD_FILE = (
    f"{PROJECT_ROOT}/SpERT/data/datasets/"
    "scierc/scierc_test.json"
)

PRED_FILE = (
    f"{PROJECT_ROOT}/SpERT/analysis_spert/results/"
    "predictions_spert_boundary_fixed_pure_matching.json"
)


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

def normalize_relation(
    head_span,
    tail_span,
    relation_type
):

    # Bei symmetrischen Relationen ist die Richtung egal.
    if relation_type in SYMMETRIC_RELATIONS:

        if head_span > tail_span:
            head_span, tail_span = (
                tail_span,
                head_span
            )

    return (
        head_span,
        tail_span,
        relation_type
    )


def f1_score(
    precision,
    recall
):

    if precision + recall == 0:
        return 0.0

    return (
        2
        * precision
        * recall
        /
        (
            precision
            +
            recall
        )
    )


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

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

    if len(gold_data) != len(pred_data):

        raise ValueError(
            "Gold und Predictions haben "
            "unterschiedlich viele Sätze."
        )


    # ==================================================
    # ENTITY EVALUATION
    # ==================================================

    gold_entities_total = 0
    pred_entities_total = 0
    correct_entities = 0


    # ==================================================
    # RELATION EVALUATION OHNE NEC
    #
    # Relationstyp + Argument-Spans müssen stimmen.
    # Entity-Typen werden nicht berücksichtigt.
    # ==================================================

    gold_relations_total = 0
    pred_relations_total = 0
    correct_relations = 0


    # ==================================================
    # RELATION EVALUATION MIT NEC
    #
    # Zusätzlich müssen die Entity-Typen stimmen.
    # ==================================================

    correct_relations_nec = 0


    # ==================================================
    # Satzweise auswerten
    # ==================================================

    for sentence_index in range(
        len(gold_data)
    ):

        gold_sentence = gold_data[
            sentence_index
        ]

        pred_sentence = pred_data[
            sentence_index
        ]


        # --------------------------------------------------
        # GOLD ENTITIES
        # --------------------------------------------------

        gold_entities = set()

        for entity in gold_sentence[
            "entities"
        ]:

            gold_entities.add(
                (
                    entity["start"],
                    entity["end"],
                    entity["type"]
                )
            )


        # --------------------------------------------------
        # PRED ENTITIES
        # --------------------------------------------------

        pred_entities = set()

        for entity in pred_sentence[
            "entities"
        ]:

            pred_entities.add(
                (
                    entity["start"],
                    entity["end"],
                    entity["type"]
                )
            )


        gold_entities_total += len(
            gold_entities
        )

        pred_entities_total += len(
            pred_entities
        )

        correct_entities += len(
            gold_entities
            &
            pred_entities
        )


        # --------------------------------------------------
        # GOLD RELATIONS
        # --------------------------------------------------

        gold_relations = set()
        gold_relations_nec = set()

        for relation in gold_sentence[
            "relations"
        ]:

            head_entity = gold_sentence[
                "entities"
            ][
                relation["head"]
            ]

            tail_entity = gold_sentence[
                "entities"
            ][
                relation["tail"]
            ]

            relation_type = relation[
                "type"
            ]

            head_span = (
                head_entity["start"],
                head_entity["end"]
            )

            tail_span = (
                tail_entity["start"],
                tail_entity["end"]
            )

            normalized = normalize_relation(
                head_span,
                tail_span,
                relation_type
            )

            gold_relations.add(
                normalized
            )

            gold_relations_nec.add(
                (
                    normalized[0],
                    head_entity["type"]
                    if normalized[0] == head_span
                    else tail_entity["type"],

                    normalized[1],
                    tail_entity["type"]
                    if normalized[1] == tail_span
                    else head_entity["type"],

                    relation_type
                )
            )


        # --------------------------------------------------
        # PRED RELATIONS
        # --------------------------------------------------

        pred_relations = set()
        pred_relations_nec = set()

        for relation in pred_sentence[
            "relations"
        ]:

            head_entity = pred_sentence[
                "entities"
            ][
                relation["head"]
            ]

            tail_entity = pred_sentence[
                "entities"
            ][
                relation["tail"]
            ]

            relation_type = relation[
                "type"
            ]

            head_span = (
                head_entity["start"],
                head_entity["end"]
            )

            tail_span = (
                tail_entity["start"],
                tail_entity["end"]
            )

            normalized = normalize_relation(
                head_span,
                tail_span,
                relation_type
            )

            pred_relations.add(
                normalized
            )

            pred_relations_nec.add(
                (
                    normalized[0],
                    head_entity["type"]
                    if normalized[0] == head_span
                    else tail_entity["type"],

                    normalized[1],
                    tail_entity["type"]
                    if normalized[1] == tail_span
                    else head_entity["type"],

                    relation_type
                )
            )


        gold_relations_total += len(
            gold_relations
        )

        pred_relations_total += len(
            pred_relations
        )

        correct_relations += len(
            gold_relations
            &
            pred_relations
        )

        correct_relations_nec += len(
            gold_relations_nec
            &
            pred_relations_nec
        )


    # ==================================================
    # METRIKEN
    # ==================================================

    entity_precision = (
        correct_entities
        /
        pred_entities_total
    )

    entity_recall = (
        correct_entities
        /
        gold_entities_total
    )

    entity_f1 = f1_score(
        entity_precision,
        entity_recall
    )


    relation_precision = (
        correct_relations
        /
        pred_relations_total
    )

    relation_recall = (
        correct_relations
        /
        gold_relations_total
    )

    relation_f1 = f1_score(
        relation_precision,
        relation_recall
    )


    relation_nec_precision = (
        correct_relations_nec
        /
        pred_relations_total
    )

    relation_nec_recall = (
        correct_relations_nec
        /
        gold_relations_total
    )

    relation_nec_f1 = f1_score(
        relation_nec_precision,
        relation_nec_recall
    )


    # ==================================================
    # AUSGABE
    # ==================================================

    print(
        "========================================"
    )

    print(
        "SpERT Boundary Intervention Evaluation "
        "(PURE Matching)"
    )

    print(
        "========================================"
    )

    print()


    print("ENTITY")
    print("Gold:", gold_entities_total)
    print("Pred:", pred_entities_total)
    print("Correct:", correct_entities)
    print(
        "Precision:",
        round(entity_precision * 100, 2)
    )
    print(
        "Recall:",
        round(entity_recall * 100, 2)
    )
    print(
        "F1:",
        round(entity_f1 * 100, 2)
    )

    print()


    print("RELATION OHNE NEC")
    print("Gold:", gold_relations_total)
    print("Pred:", pred_relations_total)
    print("Correct:", correct_relations)
    print(
        "Precision:",
        round(relation_precision * 100, 2)
    )
    print(
        "Recall:",
        round(relation_recall * 100, 2)
    )
    print(
        "F1:",
        round(relation_f1 * 100, 2)
    )

    print()


    print("RELATION MIT NEC")
    print("Gold:", gold_relations_total)
    print("Pred:", pred_relations_total)
    print("Correct:", correct_relations_nec)
    print(
        "Precision:",
        round(
            relation_nec_precision * 100,
            2
        )
    )
    print(
        "Recall:",
        round(
            relation_nec_recall * 100,
            2
        )
    )
    print(
        "F1:",
        round(
            relation_nec_f1 * 100,
            2
        )
    )

    print()


    # ==================================================
    # BASELINE ZUM VERGLEICH
    # ==================================================

    print("Baseline zum Vergleich:")
    print("Entity F1: 70.88")
    print("Relation ohne NEC F1: 52.72")
    print("Relation mit NEC F1: 39.59")


if __name__ == "__main__":
    main()