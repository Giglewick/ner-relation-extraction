"""SpERT: evaluate_spurious_intervention_spert_pure_matching.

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
    "predictions_spert_spurious_fixed_pure_matching.json"
)


# --------------------------------------------------
# Baseline
# --------------------------------------------------

BASELINE_ENTITY_F1 = 70.88383
BASELINE_REL_F1 = 52.72145
BASELINE_REL_NEC_F1 = 39.59445


# --------------------------------------------------
# Symmetrische Relationen
# --------------------------------------------------

SYMMETRIC_RELATIONS = {
    "Compare",
    "Conjunction"
}


# --------------------------------------------------
# Dateien laden
# --------------------------------------------------

def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)


# --------------------------------------------------
# Entity-Spans normalisieren
# --------------------------------------------------

def entity_key(entity):

    return (
        entity["start"],
        entity["end"],
        entity["type"]
    )


def entity_span(entity):

    return (
        entity["start"],
        entity["end"]
    )


# --------------------------------------------------
# Relationsschlüssel erzeugen
# --------------------------------------------------

def relation_key(
    relation,
    entities,
    with_nec=False
):

    head_index = relation["head"]
    tail_index = relation["tail"]

    head_entity = entities[head_index]
    tail_entity = entities[tail_index]

    if with_nec:

        head = entity_key(head_entity)
        tail = entity_key(tail_entity)

    else:

        head = entity_span(head_entity)
        tail = entity_span(tail_entity)

    relation_type = relation["type"]

    # Symmetrische Relationen:
    # Reihenfolge der Argumente ist egal.

    if relation_type in SYMMETRIC_RELATIONS:

        head, tail = sorted(
            [head, tail]
        )

    return (
        head,
        tail,
        relation_type
    )


# --------------------------------------------------
# Precision, Recall, F1
# --------------------------------------------------

def calculate_metrics(
    gold_count,
    pred_count,
    correct_count
):

    false_negatives = (
        gold_count - correct_count
    )

    false_positives = (
        pred_count - correct_count
    )

    precision = (
        correct_count / pred_count
        if pred_count > 0
        else 0.0
    )

    recall = (
        correct_count / gold_count
        if gold_count > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "gold": gold_count,
        "pred": pred_count,
        "correct": correct_count,
        "fn": false_negatives,
        "fp": false_positives,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": f1 * 100
    }


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(gold_data, pred_data):

    if len(gold_data) != len(pred_data):

        raise ValueError(
            "Gold- und Prediction-Datei enthalten "
            "unterschiedlich viele Sätze."
        )

    if len(gold_data) != 551:

        raise ValueError(
            "Erwartet wurden 551 Sätze."
        )

    entity_gold = 0
    entity_pred = 0
    entity_correct = 0

    rel_gold = 0
    rel_pred = 0
    rel_correct = 0

    rel_nec_gold = 0
    rel_nec_pred = 0
    rel_nec_correct = 0

    for sentence_index, (
        gold_sentence,
        pred_sentence
    ) in enumerate(
        zip(gold_data, pred_data)
    ):

        gold_entities = gold_sentence["entities"]
        pred_entities = pred_sentence["entities"]

        gold_relations = gold_sentence["relations"]
        pred_relations = pred_sentence["relations"]

        # --------------------------------------------------
        # Entity Evaluation
        # --------------------------------------------------

        gold_entity_set = {
            entity_key(entity)
            for entity in gold_entities
        }

        pred_entity_set = {
            entity_key(entity)
            for entity in pred_entities
        }

        entity_gold += len(gold_entity_set)
        entity_pred += len(pred_entity_set)

        entity_correct += len(
            gold_entity_set & pred_entity_set
        )

        # --------------------------------------------------
        # Relation Evaluation ohne NEC
        # --------------------------------------------------

        gold_rel_set = {
            relation_key(
                relation,
                gold_entities,
                with_nec=False
            )
            for relation in gold_relations
        }

        pred_rel_set = {
            relation_key(
                relation,
                pred_entities,
                with_nec=False
            )
            for relation in pred_relations
        }

        rel_gold += len(gold_rel_set)
        rel_pred += len(pred_rel_set)

        rel_correct += len(
            gold_rel_set & pred_rel_set
        )

        # --------------------------------------------------
        # Relation Evaluation mit NEC
        # --------------------------------------------------

        gold_rel_nec_set = {
            relation_key(
                relation,
                gold_entities,
                with_nec=True
            )
            for relation in gold_relations
        }

        pred_rel_nec_set = {
            relation_key(
                relation,
                pred_entities,
                with_nec=True
            )
            for relation in pred_relations
        }

        rel_nec_gold += len(
            gold_rel_nec_set
        )

        rel_nec_pred += len(
            pred_rel_nec_set
        )

        rel_nec_correct += len(
            gold_rel_nec_set
            &
            pred_rel_nec_set
        )

    return {
        "entity": calculate_metrics(
            entity_gold,
            entity_pred,
            entity_correct
        ),

        "relation": calculate_metrics(
            rel_gold,
            rel_pred,
            rel_correct
        ),

        "relation_nec": calculate_metrics(
            rel_nec_gold,
            rel_nec_pred,
            rel_nec_correct
        )
    }


# --------------------------------------------------
# Ergebnisse ausgeben
# --------------------------------------------------

def print_metrics(title, metrics):

    print()
    print(title)

    print("Gold:", metrics["gold"])
    print("Pred:", metrics["pred"])
    print("Correct:", metrics["correct"])
    print("FN:", metrics["fn"])
    print("FP:", metrics["fp"])

    print(
        "Precision:",
        f'{metrics["precision"]:.2f}'
    )

    print(
        "Recall:",
        f'{metrics["recall"]:.2f}'
    )

    print(
        "F1:",
        f'{metrics["f1"]:.2f}'
    )


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    print("========================================")
    print(
        "SpERT Spurious Intervention Evaluation "
        "(PURE Matching)"
    )
    print("========================================")

    gold_data = load_json(GOLD_FILE)
    pred_data = load_json(PRED_FILE)

    results = evaluate(
        gold_data,
        pred_data
    )

    print_metrics(
        "ENTITY",
        results["entity"]
    )

    print_metrics(
        "RELATION OHNE NEC",
        results["relation"]
    )

    print_metrics(
        "RELATION MIT NEC",
        results["relation_nec"]
    )

    print()
    print("Baseline zum Vergleich:")

    print(
        "Entity F1:",
        f"{BASELINE_ENTITY_F1:.2f}"
    )

    print(
        "Relation ohne NEC F1:",
        f"{BASELINE_REL_F1:.2f}"
    )

    print(
        "Relation mit NEC F1:",
        f"{BASELINE_REL_NEC_F1:.2f}"
    )

    print()

    print(
        "NER-F1 Veränderung gegenüber Baseline:",
        f'{results["entity"]["f1"] - BASELINE_ENTITY_F1:.2f}',
        "Prozentpunkte"
    )

    print(
        "REL-F1 Veränderung gegenüber Baseline:",
        f'{results["relation"]["f1"] - BASELINE_REL_F1:.2f}',
        "Prozentpunkte"
    )

    print(
        "REL-NEC-F1 Veränderung gegenüber Baseline:",
        f'{results["relation_nec"]["f1"] - BASELINE_REL_NEC_F1:.2f}',
        "Prozentpunkte"
    )


if __name__ == "__main__":
    main()
