"""SpERT: analysis_entity_errors_spert_pure_matching.

Ermittelt Entity-Fehler durch den Vergleich von Gold-Annotationen und gespeicherten Modellvorhersagen.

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
OUTPUT_FILE = str(PROJECT_ROOT / "SpERT/analysis_spert/results/entity_errors_spert_pure_matching.csv")

# --------------------------------------------------
# Hilfsfunktionen
# --------------------------------------------------

def entity_tuple(entity):
    """
    Entity als Tupel:
    (start, end, type)

    SpERT verwendet end-exklusive Spans:
    [start, end)
    """

    return (
        entity["start"],
        entity["end"],
        entity["type"]
    )


def ueberlappung(gold, pred):
    """
    Anzahl überlappender Tokens zweier Spans.

    SpERT verwendet end-exklusive Grenzen.
    """

    gold_start, gold_end, _ = gold
    pred_start, pred_end, _ = pred

    start = max(
        gold_start,
        pred_start
    )

    end = min(
        gold_end,
        pred_end
    )

    return max(
        0,
        end - start
    )


def entity_text(tokens, start, end):
    """
    Text einer Entity.
    end ist exklusiv.
    """

    return " ".join(
        tokens[start:end]
    )


def boundary_detail(gold, pred):
    """
    Bestimmt, welche Grenze falsch ist.
    """

    gold_start, gold_end, _ = gold
    pred_start, pred_end, _ = pred

    links_falsch = (
        gold_start != pred_start
    )

    rechts_falsch = (
        gold_end != pred_end
    )

    if links_falsch and rechts_falsch:
        return "both"

    if links_falsch:
        return "left"

    if rechts_falsch:
        return "right"

    return ""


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


    # --------------------------------------------------
    # Grundkontrollen
    # --------------------------------------------------

    if len(gold_data) != len(pred_data):
        raise ValueError(
            "Gold und Predictions haben "
            "unterschiedlich viele Sätze."
        )


    ergebnisse = []

    zaehler = {
        "correct": 0,
        "missing": 0,
        "spurious": 0,
        "type_error": 0,
        "boundary_error": 0,
        "boundary_and_type_error": 0
    }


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


        # Sicherheitskontrolle:
        # Gold und Prediction müssen denselben Satz haben.
        if gold_tokens != pred_tokens:

            raise ValueError(
                "Token-Unterschied bei Satz "
                + str(sentence_index)
            )


        gold_entities = [
            entity_tuple(e)
            for e in gold_sentence["entities"]
        ]

        pred_entities = [
            entity_tuple(e)
            for e in pred_sentence["entities"]
        ]


        # Bereits zugeordnete Entities
        gold_verwendet = set()
        pred_verwendet = set()


        # ==================================================
        # 1. Exakter Span + exakter Typ = correct
        # ==================================================

        for g_index, gold in enumerate(
            gold_entities
        ):

            for p_index, pred in enumerate(
                pred_entities
            ):

                if p_index in pred_verwendet:
                    continue

                if gold == pred:

                    gold_verwendet.add(
                        g_index
                    )

                    pred_verwendet.add(
                        p_index
                    )

                    start, end, typ = gold

                    ergebnisse.append({
                        "sentence_index": sentence_index,
                        "orig_id": gold_sentence.get(
                            "orig_id",
                            ""
                        ),
                        "sentence_text": " ".join(
                            gold_tokens
                        ),
                        "gold_start": start,
                        "gold_end": end,
                        "gold_text": entity_text(
                            gold_tokens,
                            start,
                            end
                        ),
                        "gold_type": typ,
                        "pred_start": start,
                        "pred_end": end,
                        "pred_text": entity_text(
                            gold_tokens,
                            start,
                            end
                        ),
                        "pred_type": typ,
                        "error_type": "correct",
                        "boundary_detail": ""
                    })

                    zaehler[
                        "correct"
                    ] += 1

                    break


        # ==================================================
        # 2. Exakter Span, aber falscher Typ
        # ==================================================

        for g_index, gold in enumerate(
            gold_entities
        ):

            if g_index in gold_verwendet:
                continue

            for p_index, pred in enumerate(
                pred_entities
            ):

                if p_index in pred_verwendet:
                    continue

                gleicher_span = (
                    gold[0] == pred[0]
                    and
                    gold[1] == pred[1]
                )

                anderer_typ = (
                    gold[2] != pred[2]
                )

                if gleicher_span and anderer_typ:

                    gold_verwendet.add(
                        g_index
                    )

                    pred_verwendet.add(
                        p_index
                    )

                    ergebnisse.append({
                        "sentence_index": sentence_index,
                        "orig_id": gold_sentence.get(
                            "orig_id",
                            ""
                        ),
                        "sentence_text": " ".join(
                            gold_tokens
                        ),
                        "gold_start": gold[0],
                        "gold_end": gold[1],
                        "gold_text": entity_text(
                            gold_tokens,
                            gold[0],
                            gold[1]
                        ),
                        "gold_type": gold[2],
                        "pred_start": pred[0],
                        "pred_end": pred[1],
                        "pred_text": entity_text(
                            gold_tokens,
                            pred[0],
                            pred[1]
                        ),
                        "pred_type": pred[2],
                        "error_type": "type_error",
                        "boundary_detail": ""
                    })

                    zaehler[
                        "type_error"
                    ] += 1

                    break


        # ==================================================
        # 3. Überlappende Spans
        #
        # PURE-artiges Matching:
        # Die verbleibenden Gold-Entities werden der Reihe
        # nach betrachtet.
        #
        # Für jede Gold-Entity wird die noch freie
        # Prediction mit der größten Token-Überlappung
        # ausgewählt.
        # ==================================================

        for g_index, gold in enumerate(
            gold_entities
        ):

            if g_index in gold_verwendet:
                continue

            beste_prediction = None
            groesste_ueberlappung = 0

            for p_index, pred in enumerate(
                pred_entities
            ):

                if p_index in pred_verwendet:
                    continue

                overlap = ueberlappung(
                    gold,
                    pred
                )

                # Bei Gleichstand bleibt die zuerst
                # gefundene Prediction bestehen.
                if overlap > groesste_ueberlappung:

                    groesste_ueberlappung = overlap
                    beste_prediction = p_index


            # Keine überlappende Prediction gefunden
            if beste_prediction is None:
                continue


            p_index = beste_prediction

            pred = pred_entities[
                p_index
            ]


            gold_verwendet.add(
                g_index
            )

            pred_verwendet.add(
                p_index
            )


            if gold[2] == pred[2]:

                fehler_typ = (
                    "boundary_error"
                )

            else:

                fehler_typ = (
                    "boundary_and_type_error"
                )


            ergebnisse.append({
                "sentence_index": sentence_index,
                "orig_id": gold_sentence.get(
                    "orig_id",
                    ""
                ),
                "sentence_text": " ".join(
                    gold_tokens
                ),
                "gold_start": gold[0],
                "gold_end": gold[1],
                "gold_text": entity_text(
                    gold_tokens,
                    gold[0],
                    gold[1]
                ),
                "gold_type": gold[2],
                "pred_start": pred[0],
                "pred_end": pred[1],
                "pred_text": entity_text(
                    gold_tokens,
                    pred[0],
                    pred[1]
                ),
                "pred_type": pred[2],
                "error_type": fehler_typ,
                "boundary_detail": boundary_detail(
                    gold,
                    pred
                )
            })

            zaehler[
                fehler_typ
            ] += 1


        # ==================================================
        # 4. Nicht zugeordnetes Gold = missing
        # ==================================================

        for g_index, gold in enumerate(
            gold_entities
        ):

            if g_index in gold_verwendet:
                continue

            ergebnisse.append({
                "sentence_index": sentence_index,
                "orig_id": gold_sentence.get(
                    "orig_id",
                    ""
                ),
                "sentence_text": " ".join(
                    gold_tokens
                ),
                "gold_start": gold[0],
                "gold_end": gold[1],
                "gold_text": entity_text(
                    gold_tokens,
                    gold[0],
                    gold[1]
                ),
                "gold_type": gold[2],
                "pred_start": "",
                "pred_end": "",
                "pred_text": "",
                "pred_type": "",
                "error_type": "missing",
                "boundary_detail": ""
            })

            zaehler[
                "missing"
            ] += 1


        # ==================================================
        # 5. Nicht zugeordnete Prediction = spurious
        # ==================================================

        for p_index, pred in enumerate(
            pred_entities
        ):

            if p_index in pred_verwendet:
                continue

            ergebnisse.append({
                "sentence_index": sentence_index,
                "orig_id": gold_sentence.get(
                    "orig_id",
                    ""
                ),
                "sentence_text": " ".join(
                    gold_tokens
                ),
                "gold_start": "",
                "gold_end": "",
                "gold_text": "",
                "gold_type": "",
                "pred_start": pred[0],
                "pred_end": pred[1],
                "pred_text": entity_text(
                    gold_tokens,
                    pred[0],
                    pred[1]
                ),
                "pred_type": pred[2],
                "error_type": "spurious",
                "boundary_detail": ""
            })

            zaehler[
                "spurious"
            ] += 1


    # --------------------------------------------------
    # CSV speichern
    # --------------------------------------------------

    fieldnames = [
        "sentence_index",
        "orig_id",
        "sentence_text",
        "gold_start",
        "gold_end",
        "gold_text",
        "gold_type",
        "pred_start",
        "pred_end",
        "pred_text",
        "pred_type",
        "error_type",
        "boundary_detail"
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
    # Kontrolle
    # --------------------------------------------------

    gold_gesamt = sum(
        len(x["entities"])
        for x in gold_data
    )

    pred_gesamt = sum(
        len(x["entities"])
        for x in pred_data
    )


    print(
        "---- SpERT Entity Error Analysis "
        "(PURE Matching) ----"
    )

    print()

    print(
        "Sätze:",
        len(gold_data)
    )

    print(
        "Gold Entities:",
        gold_gesamt
    )

    print(
        "Predicted Entities:",
        pred_gesamt
    )

    print()


    for name, anzahl in zaehler.items():

        print(
            name + ":",
            anzahl
        )


    print()


    gold_klassifiziert = (
        zaehler["correct"]
        + zaehler["missing"]
        + zaehler["type_error"]
        + zaehler["boundary_error"]
        + zaehler["boundary_and_type_error"]
    )

    pred_klassifiziert = (
        zaehler["correct"]
        + zaehler["spurious"]
        + zaehler["type_error"]
        + zaehler["boundary_error"]
        + zaehler["boundary_and_type_error"]
    )


    print(
        "Gold klassifiziert:",
        gold_klassifiziert
    )

    print(
        "Predictions klassifiziert:",
        pred_klassifiziert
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