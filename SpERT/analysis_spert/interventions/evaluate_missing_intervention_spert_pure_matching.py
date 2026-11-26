"""SpERT: evaluate_missing_intervention_spert_pure_matching.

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
    "predictions_spert_missing_fixed_pure_matching.json"
)


# --------------------------------------------------
# Baseline-Werte
# --------------------------------------------------

BASELINE_ENTITY_F1 = 70.88383
BASELINE_REL_F1 = 52.72145
BASELINE_REL_NEC_F1 = 39.59445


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


def calculate_metrics(correct, gold_total, pred_total):

    precision = (
        correct / pred_total
        if pred_total > 0
        else 0.0
    )

    recall = (
        correct / gold_total
        if gold_total > 0
        else 0.0
    )

    f1 = f1_score(precision, recall)

    fn = gold_total - correct
    fp = pred_total - correct

    return precision, recall, f1, fn, fp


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
    # Satzweise auswerten
    # --------------------------------------------------

    for sentence_index in range(len(gold_data)):

        gold_sentence = gold_data[sentence_index]
        pred_sentence = pred_data[sentence_index]

        # --------------------------------------------------
        # Entities
        # --------------------------------------------------

        gold_entities = set()
        pred_entities = set()

        for entity in gold_sentence["entities"]:

            gold_entities.add(
                (
                    entity["start"],
                    entity["end"],
                    entity["type"]
                )
            )

        for entity in pred_sentence["entities"]:

            pred_entities.add(
                (
                    entity["start"],
                    entity["end"],
                    entity["type"]
                )
            )

        gold_entities_total += len(gold_entities)
        pred_entities_total += len(pred_entities)

        correct_entities += len(
            gold_entities & pred_entities
        )

        # --------------------------------------------------
        # Gold-Relationen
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

            head_span = (
                head_entity["start"],
                head_entity["end"]
            )

            tail_span = (
                tail_entity["start"],
                tail_entity["end"]
            )

            relation_type = relation["type"]

            normalized = normalize_relation(
                head_span,
                tail_span,
                relation_type
            )

            gold_relations.add(normalized)

            # Entity-Typen passend zur normalisierten
            # Reihenfolge zuordnen
            if normalized[0] == head_span:
                first_type = head_entity["type"]
                second_type = tail_entity["type"]
            else:
                first_type = tail_entity["type"]
                second_type = head_entity["type"]

            gold_relations_nec.add(
                (
                    normalized[0],
                    first_type,
                    normalized[1],
                    second_type,
                    relation_type
                )
            )

        # --------------------------------------------------
        # Vorhergesagte Relationen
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

            head_span = (
                head_entity["start"],
                head_entity["end"]
            )

            tail_span = (
                tail_entity["start"],
                tail_entity["end"]
            )

            relation_type = relation["type"]

            normalized = normalize_relation(
                head_span,
                tail_span,
                relation_type
            )

            pred_relations.add(normalized)

            if normalized[0] == head_span:
                first_type = head_entity["type"]
                second_type = tail_entity["type"]
            else:
                first_type = tail_entity["type"]
                second_type = head_entity["type"]

            pred_relations_nec.add(
                (
                    normalized[0],
                    first_type,
                    normalized[1],
                    second_type,
                    relation_type
                )
            )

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

    (
        entity_precision,
        entity_recall,
        entity_f1,
        entity_fn,
        entity_fp
    ) = calculate_metrics(
        correct_entities,
        gold_entities_total,
        pred_entities_total
    )

    (
        relation_precision,
        relation_recall,
        relation_f1,
        relation_fn,
        relation_fp
    ) = calculate_metrics(
        correct_relations,
        gold_relations_total,
        pred_relations_total
    )

    (
        relation_nec_precision,
        relation_nec_recall,
        relation_nec_f1,
        relation_nec_fn,
        relation_nec_fp
    ) = calculate_metrics(
        correct_relations_nec,
        gold_relations_total,
        pred_relations_total
    )

    # --------------------------------------------------
    # Ausgabe
    # --------------------------------------------------

    print("========================================")
    print(
        "SpERT Missing Intervention Evaluation "
        "(PURE Matching)"
    )
    print("========================================")
    print()

    print("ENTITY")
    print("Gold:", gold_entities_total)
    print("Pred:", pred_entities_total)
    print("Correct:", correct_entities)
    print("FN:", entity_fn)
    print("FP:", entity_fp)
    print("Precision:", round(entity_precision * 100, 2))
    print("Recall:", round(entity_recall * 100, 2))
    print("F1:", round(entity_f1 * 100, 2))
    print()

    print("RELATION OHNE NEC")
    print("Gold:", gold_relations_total)
    print("Pred:", pred_relations_total)
    print("Correct:", correct_relations)
    print("FN:", relation_fn)
    print("FP:", relation_fp)
    print("Precision:", round(relation_precision * 100, 2))
    print("Recall:", round(relation_recall * 100, 2))
    print("F1:", round(relation_f1 * 100, 2))
    print()

    print("RELATION MIT NEC")
    print("Gold:", gold_relations_total)
    print("Pred:", pred_relations_total)
    print("Correct:", correct_relations_nec)
    print("FN:", relation_nec_fn)
    print("FP:", relation_nec_fp)
    print("Precision:", round(relation_nec_precision * 100, 2))
    print("Recall:", round(relation_nec_recall * 100, 2))
    print("F1:", round(relation_nec_f1 * 100, 2))
    print()

    print("Baseline zum Vergleich:")
    print("Entity F1:", round(BASELINE_ENTITY_F1, 2))
    print("Relation ohne NEC F1:", round(BASELINE_REL_F1, 2))
    print("Relation mit NEC F1:", round(BASELINE_REL_NEC_F1, 2))
    print()

    print(
        "NER-F1 Veränderung gegenüber Baseline:",
        round(
            entity_f1 * 100 - BASELINE_ENTITY_F1,
            2
        ),
        "Prozentpunkte"
    )

    print(
        "REL-F1 Veränderung gegenüber Baseline:",
        round(
            relation_f1 * 100 - BASELINE_REL_F1,
            2
        ),
        "Prozentpunkte"
    )

    print(
        "REL-NEC-F1 Veränderung gegenüber Baseline:",
        round(
            relation_nec_f1 * 100 - BASELINE_REL_NEC_F1,
            2
        ),
        "Prozentpunkte"
    )


if __name__ == "__main__":
    main()
