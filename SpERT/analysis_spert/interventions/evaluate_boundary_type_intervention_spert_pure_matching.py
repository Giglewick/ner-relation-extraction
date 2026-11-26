"""SpERT: evaluate_boundary_type_intervention_spert_pure_matching.

Berechnet die Evaluationskennzahlen aus bereits gespeicherten Vorhersagen nach dieser SpERT-Intervention.

Hinweis zur Reproduktion:
    Arbeitet mit gespeicherten Vorhersagen; die Modellinferenz ist hierfür nicht erforderlich.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]

import json


# --------------------------------------------------
# Dateien
# --------------------------------------------------

GOLD_FILE = (
    f"{PROJECT_ROOT}/SpERT/data/datasets/"
    "scierc/scierc_test.json"
)

PRED_FILE = (
    f"{PROJECT_ROOT}/SpERT/analysis_spert/results/"
    "predictions_spert_boundary_type_fixed_pure_matching.json"
)


# --------------------------------------------------
# Symmetrische Relationstypen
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


def f1_score(precision, recall):

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def calculate_metrics(correct, predicted, gold):

    precision = (
        correct / predicted
        if predicted > 0 else 0.0
    )

    recall = (
        correct / gold
        if gold > 0 else 0.0
    )

    f1 = f1_score(precision, recall)

    return precision, recall, f1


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

    if len(gold_data) != 551:
        raise ValueError(
            "Erwartet wurden 551 Sätze."
        )

    # --------------------------------------------------
    # Zähler
    # --------------------------------------------------

    gold_entities_total = 0
    pred_entities_total = 0
    correct_entities = 0

    gold_relations_total = 0
    pred_relations_total = 0
    correct_relations = 0
    correct_relations_nec = 0

    # --------------------------------------------------
    # Satzweise Evaluation
    # --------------------------------------------------

    for sentence_index in range(len(gold_data)):

        gold_sentence = gold_data[sentence_index]
        pred_sentence = pred_data[sentence_index]

        # --------------------------------------------------
        # Entities
        # --------------------------------------------------

        gold_entities = {
            (
                entity["start"],
                entity["end"],
                entity["type"]
            )
            for entity in gold_sentence["entities"]
        }

        pred_entities = {
            (
                entity["start"],
                entity["end"],
                entity["type"]
            )
            for entity in pred_sentence["entities"]
        }

        gold_entities_total += len(gold_entities)
        pred_entities_total += len(pred_entities)

        correct_entities += len(
            gold_entities & pred_entities
        )

        # --------------------------------------------------
        # Gold Relations
        # --------------------------------------------------

        gold_relations = set()
        gold_relations_nec = set()

        for relation in gold_sentence["relations"]:

            head_entity = gold_sentence["entities"][
                relation["head"]
            ]

            tail_entity = gold_sentence["entities"][
                relation["tail"]
            ]

            relation_type = relation["type"]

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

            gold_relations.add(normalized)

            # REL_NEC berücksichtigt zusätzlich Entity-Typen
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
        # Predicted Relations
        # --------------------------------------------------

        pred_relations = set()
        pred_relations_nec = set()

        for relation in pred_sentence["relations"]:

            head_entity = pred_sentence["entities"][
                relation["head"]
            ]

            tail_entity = pred_sentence["entities"][
                relation["tail"]
            ]

            relation_type = relation["type"]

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

            pred_relations.add(normalized)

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

        # --------------------------------------------------
        # Relation-Zähler
        # --------------------------------------------------

        gold_relations_total += len(gold_relations)
        pred_relations_total += len(pred_relations)

        correct_relations += len(
            gold_relations & pred_relations
        )

        correct_relations_nec += len(
            gold_relations_nec & pred_relations_nec
        )

    # --------------------------------------------------
    # Metriken berechnen
    # --------------------------------------------------

    entity_p, entity_r, entity_f1 = calculate_metrics(
        correct_entities,
        pred_entities_total,
        gold_entities_total
    )

    relation_p, relation_r, relation_f1 = calculate_metrics(
        correct_relations,
        pred_relations_total,
        gold_relations_total
    )

    nec_p, nec_r, nec_f1 = calculate_metrics(
        correct_relations_nec,
        pred_relations_total,
        gold_relations_total
    )

    # --------------------------------------------------
    # Ergebnisse ausgeben
    # --------------------------------------------------

    print("========================================")
    print(
        "SpERT Boundary+Type Intervention Evaluation "
        "(PURE Matching)"
    )
    print("========================================")
    print()

    print("ENTITY")
    print("Gold:", gold_entities_total)
    print("Pred:", pred_entities_total)
    print("Correct:", correct_entities)
    print("Precision:", round(entity_p * 100, 2))
    print("Recall:", round(entity_r * 100, 2))
    print("F1:", round(entity_f1 * 100, 2))
    print()

    print("RELATION OHNE NEC")
    print("Gold:", gold_relations_total)
    print("Pred:", pred_relations_total)
    print("Correct:", correct_relations)
    print("FN:", gold_relations_total - correct_relations)
    print("FP:", pred_relations_total - correct_relations)
    print("Precision:", round(relation_p * 100, 2))
    print("Recall:", round(relation_r * 100, 2))
    print("F1:", round(relation_f1 * 100, 2))
    print()

    print("RELATION MIT NEC")
    print("Gold:", gold_relations_total)
    print("Pred:", pred_relations_total)
    print("Correct:", correct_relations_nec)
    print("Precision:", round(nec_p * 100, 2))
    print("Recall:", round(nec_r * 100, 2))
    print("F1:", round(nec_f1 * 100, 2))
    print()

    # --------------------------------------------------
    # Baseline-Vergleich
    # --------------------------------------------------

    print("Baseline zum Vergleich:")
    print("Entity F1: 70.88")
    print("Relation ohne NEC F1: 52.72")
    print("Relation mit NEC F1: 39.59")

    print()
    print(
        "REL-F1 Veränderung gegenüber Baseline:",
        round(relation_f1 * 100 - 52.72145144076842, 2),
        "Prozentpunkte"
    )


if __name__ == "__main__":
    main()