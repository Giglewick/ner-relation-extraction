"""SpERT: run_boundary_type_intervention_spert_pure_matching.

Führt die jeweilige SpERT-Intervention mit dem Modell aus und speichert die neuen Vorhersagen.

Hinweis zur Reproduktion:
    Benötigt zusätzlich den originalen SpERT-Modellcode, Modellgewichte und passende Bibliotheken. In dieser Arbeitskopie nicht vollständig ausgeführt.
    Siehe README.md und PRUEFPROTOKOLL.md für den geprüften Ausführungsumfang.
"""

import sys
from pathlib import Path

# Repository-Pfad aus dem Speicherort dieser Datei ableiten.
SPERT_ROOT = Path(__file__).resolve().parents[2]
import json
import copy
import logging

import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer, BertConfig
from tqdm import tqdm


# --------------------------------------------------
# SpERT importierbar machen
# --------------------------------------------------

sys.path.insert(0, str(SPERT_ROOT))

from spert import models
from spert import util
from spert import sampling
from spert import prediction

from spert.entities import Dataset
from spert.input_reader import JsonInputReader


# --------------------------------------------------
# Dateien
# --------------------------------------------------

DATASET_FILE = (
    f"{SPERT_ROOT}/data/datasets/"
    "scierc/scierc_test.json"
)

TYPES_FILE = (
    f"{SPERT_ROOT}/data/datasets/"
    "scierc/scierc_types.json"
)

MODEL_PATH = (
    f"{SPERT_ROOT}/data/models/scierc"
)

BASELINE_FILE = (
    f"{SPERT_ROOT}/data/log/scierc_eval/"
    "2026-09-04_15:17:22.959488/"
    "predictions_test_epoch_0.json"
)

MAPPING_FILE = (
    f"{SPERT_ROOT}/analysis_spert/interventions/"
    "boundary_type_mapping_pure_matching.json"
)

OUTPUT_FILE = (
    f"{SPERT_ROOT}/analysis_spert/results/"
    "predictions_spert_boundary_type_fixed_pure_matching.json"
)

TEMP_FILE = (
    f"{SPERT_ROOT}/analysis_spert/interventions/"
    "tmp_boundary_type_predictions_pure_matching.json"
)


# --------------------------------------------------
# SpERT-Einstellungen
# --------------------------------------------------

MAX_SPAN_SIZE = 10
MAX_PAIRS = 1000
REL_FILTER_THRESHOLD = 0.4
SIZE_EMBEDDING = 25
PROP_DROP = 0.1
FREEZE_TRANSFORMER = False


# --------------------------------------------------
# Logger
# --------------------------------------------------

logger = logging.getLogger(
    "spert_boundary_type_intervention_pure_matching"
)

logger.setLevel(logging.INFO)

if not logger.handlers:
    logger.addHandler(
        logging.StreamHandler()
    )


# --------------------------------------------------
# Mapping laden
# --------------------------------------------------

def load_mappings():

    with open(
        MAPPING_FILE,
        "r",
        encoding="utf-8"
    ) as f:
        mappings = json.load(f)

    by_sentence = {}

    for mapping in mappings:

        sentence_index = mapping[
            "sentence_index"
        ]

        if sentence_index not in by_sentence:
            by_sentence[sentence_index] = []

        by_sentence[
            sentence_index
        ].append(mapping)

    return mappings, by_sentence


# --------------------------------------------------
# Entity-Typ -> interne ID
# --------------------------------------------------

def create_entity_type_mapping(
    input_reader
):

    mapping = {}

    for type_index in range(
        1,
        input_reader.entity_type_count
    ):

        entity_type = (
            input_reader.get_entity_type(
                type_index
            )
        )

        mapping[
            entity_type.identifier
        ] = type_index

    return mapping


# --------------------------------------------------
# Tokenspan -> interner SpERT/BERT-Span
# --------------------------------------------------

def token_span_to_internal_span(
    doc,
    start,
    end
):

    tokens = doc.tokens[start:end]

    if len(tokens) == 0:

        raise ValueError(
            "Leerer Tokenspan: "
            + str((start, end))
        )

    return tuple(tokens.span)


# --------------------------------------------------
# Kandidatenindex finden
# --------------------------------------------------

def find_candidate_index(
    entity_spans,
    wanted_span
):

    for index, span in enumerate(
        entity_spans
    ):

        current_span = tuple(
            span.tolist()
        )

        if current_span == wanted_span:
            return index

    return None


# --------------------------------------------------
# Relation-Paare erzeugen
# --------------------------------------------------

def create_relation_candidates(
    active_indices,
    entity_spans,
    context_size,
    device
):

    relations = []
    rel_masks = []

    for i1 in active_indices:

        s1 = entity_spans[
            i1
        ].tolist()

        for i2 in active_indices:

            if i1 == i2:
                continue

            s2 = entity_spans[
                i2
            ].tolist()

            relations.append(
                (i1, i2)
            )

            rel_masks.append(
                sampling.create_rel_mask(
                    s1,
                    s2,
                    context_size
                )
            )

    if not relations:

        relation_tensor = torch.tensor(
            [[[0, 0]]],
            dtype=torch.long,
            device=device
        )

        rel_mask_tensor = torch.zeros(
            [1, 1, context_size],
            dtype=torch.bool,
            device=device
        )

        return (
            relation_tensor,
            rel_mask_tensor,
            False
        )

    relation_tensor = torch.tensor(
        relations,
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

    rel_mask_tensor = torch.stack(
        rel_masks
    ).to(device).unsqueeze(0)

    return (
        relation_tensor,
        rel_mask_tensor,
        True
    )


# --------------------------------------------------
# Modell laden
# --------------------------------------------------

def load_model(
    tokenizer,
    input_reader,
    device
):

    model_class = models.get_model(
        "spert"
    )

    config = BertConfig.from_pretrained(
        MODEL_PATH
    )

    util.check_version(
        config,
        model_class,
        MODEL_PATH
    )

    config.spert_version = (
        model_class.VERSION
    )

    model = model_class.from_pretrained(
        MODEL_PATH,

        config=config,

        cls_token=(
            tokenizer.convert_tokens_to_ids(
                "[CLS]"
            )
        ),

        relation_types=(
            input_reader.relation_type_count
            - 1
        ),

        entity_types=(
            input_reader.entity_type_count
        ),

        max_pairs=MAX_PAIRS,

        prop_drop=PROP_DROP,

        size_embedding=SIZE_EMBEDDING,

        freeze_transformer=(
            FREEZE_TRANSFORMER
        )
    )

    model.to(device)
    model.eval()

    return model


# --------------------------------------------------
# Boundary + Type Intervention für einen Satz
# --------------------------------------------------

def intervene_sentence(
    model,
    batch,
    doc,
    sentence_index,
    mappings,
    entity_type_mapping,
    input_reader,
    device
):

    corrected = 0
    skipped = 0
    removed = 0
    inserted = 0
    already_active = 0

    # --------------------------------------------------
    # Transformer
    # --------------------------------------------------

    context_masks = batch[
        "context_masks"
    ].float()

    h = model.bert(
        input_ids=batch[
            "encodings"
        ],
        attention_mask=context_masks
    )["last_hidden_state"]

    context_size = (
        context_masks.shape[-1]
    )

    # --------------------------------------------------
    # Entity Classification
    # --------------------------------------------------

    size_embeddings = (
        model.size_embeddings(
            batch["entity_sizes"]
        )
    )

    (
        entity_logits,
        entity_spans_pool
    ) = model._classify_entities(
        batch["encodings"],
        h,
        batch["entity_masks"],
        size_embeddings
    )

    entity_types = (
        entity_logits.argmax(
            dim=-1
        )
        *
        batch[
            "entity_sample_masks"
        ].long()
    )

    corrected_entity_types = (
        entity_types.clone()
    )

    entity_spans = batch[
        "entity_spans"
    ][0]

    # --------------------------------------------------
    # Boundary + Type korrigieren
    # --------------------------------------------------

    for mapping in mappings:

        pred_start = mapping[
            "pred_start"
        ]

        pred_end = mapping[
            "pred_end"
        ]

        gold_start = mapping[
            "gold_start"
        ]

        gold_end = mapping[
            "gold_end"
        ]

        gold_type = mapping[
            "gold_type"
        ]

        pred_internal_span = (
            token_span_to_internal_span(
                doc,
                pred_start,
                pred_end
            )
        )

        pred_index = (
            find_candidate_index(
                entity_spans,
                pred_internal_span
            )
        )

        if pred_index is None:

            raise ValueError(
                "Pred-Span nicht gefunden: "
                + str(
                    (
                        sentence_index,
                        pred_start,
                        pred_end
                    )
                )
            )

        # --------------------------------------------------
        # Gold-Span außerhalb des Kandidatenraums?
        # --------------------------------------------------

        gold_length = (
            gold_end
            -
            gold_start
        )

        if gold_length > MAX_SPAN_SIZE:

            print(
                "Übersprungen - Gold-Span zu lang:",
                sentence_index,
                gold_start,
                gold_end,
                gold_length,
                mapping["gold_text"]
            )

            skipped += 1
            continue

        gold_internal_span = (
            token_span_to_internal_span(
                doc,
                gold_start,
                gold_end
            )
        )

        gold_index = (
            find_candidate_index(
                entity_spans,
                gold_internal_span
            )
        )

        if gold_index is None:

            print(
                "Übersprungen - Gold-Span nicht "
                "im Kandidatenraum:",
                sentence_index,
                gold_start,
                gold_end,
                mapping["gold_text"]
            )

            skipped += 1
            continue

        if gold_type not in entity_type_mapping:

            raise ValueError(
                "Unbekannter Entity-Typ: "
                + gold_type
            )

        # --------------------------------------------------
        # Falschen Span entfernen
        # --------------------------------------------------

        if (
            corrected_entity_types[
                0,
                pred_index
            ].item()
            != 0
        ):
            removed += 1

        corrected_entity_types[
            0,
            pred_index
        ] = 0

        # --------------------------------------------------
        # Gold-Span mit korrektem Typ einsetzen
        # --------------------------------------------------

        if (
            corrected_entity_types[
                0,
                gold_index
            ].item()
            != 0
        ):
            already_active += 1

        corrected_entity_types[
            0,
            gold_index
        ] = entity_type_mapping[
            gold_type
        ]

        inserted += 1
        corrected += 1

    # --------------------------------------------------
    # Aktive Entities
    # --------------------------------------------------

    active_indices = (
        (
            corrected_entity_types[0]
            != 0
        )
        .nonzero()
        .view(-1)
        .tolist()
    )

    # --------------------------------------------------
    # Relation-Paare neu bilden
    # --------------------------------------------------

    (
        relations,
        rel_masks,
        has_relations
    ) = create_relation_candidates(
        active_indices,
        entity_spans,
        context_size,
        device
    )

    # --------------------------------------------------
    # Relation Classification
    # --------------------------------------------------

    if has_relations:

        relation_count = (
            relations.shape[1]
        )

        h_large = (
            h.unsqueeze(1).repeat(
                1,
                max(
                    min(
                        relation_count,
                        MAX_PAIRS
                    ),
                    1
                ),
                1,
                1
            )
        )

        rel_clf = torch.zeros(
            [
                1,
                relation_count,
                model._relation_types
            ],
            device=device
        )

        for start in range(
            0,
            relation_count,
            MAX_PAIRS
        ):

            chunk_rel_logits = (
                model._classify_relations(
                    entity_spans_pool,
                    size_embeddings,
                    relations,
                    rel_masks,
                    h_large,
                    start
                )
            )

            chunk_rel_clf = (
                torch.sigmoid(
                    chunk_rel_logits
                )
            )

            rel_clf[
                :,
                start:start + MAX_PAIRS,
                :
            ] = chunk_rel_clf

    else:

        rel_clf = torch.zeros(
            [
                1,
                1,
                model._relation_types
            ],
            device=device
        )

    # --------------------------------------------------
    # Entity probabilities
    # --------------------------------------------------

    entity_probs = torch.softmax(
        entity_logits,
        dim=2
    )

    # --------------------------------------------------
    # Relation Threshold
    # --------------------------------------------------

    rel_clf[
        rel_clf
        <
        REL_FILTER_THRESHOLD
    ] = 0

    # --------------------------------------------------
    # Predictions konvertieren
    # --------------------------------------------------

    pred_entities = (
        prediction._convert_pred_entities(
            corrected_entity_types[0],
            batch["entity_spans"][0],
            entity_probs[0],
            input_reader
        )
    )

    pred_relations = (
        prediction._convert_pred_relations(
            rel_clf[0],
            relations[0],
            corrected_entity_types[0],
            batch["entity_spans"][0],
            input_reader
        )
    )

    return (
        pred_entities,
        pred_relations,
        {
            "corrected": corrected,
            "skipped": skipped,
            "removed": removed,
            "inserted": inserted,
            "already_active": already_active
        }
    )


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():

    print(
        "========================================"
    )

    print(
        "SpERT Boundary+Type Intervention "
        "(PURE Matching)"
    )

    print(
        "========================================"
    )

    print()

    device = torch.device(
        "cpu"
    )

    # --------------------------------------------------
    # Mapping
    # --------------------------------------------------

    (
        all_mappings,
        mappings_by_sentence
    ) = load_mappings()

    print(
        "Boundary+Type-Mappings geladen:",
        len(all_mappings)
    )

    print(
        "Betroffene Sätze:",
        len(mappings_by_sentence)
    )

    print()

    if len(all_mappings) != 36:

        raise ValueError(
            "Erwartet wurden 36 "
            "Boundary+Type-Mappings."
        )

    # --------------------------------------------------
    # Baseline
    # --------------------------------------------------

    with open(
        BASELINE_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        baseline_predictions = (
            json.load(f)
        )

    if len(baseline_predictions) != 551:

        raise ValueError(
            "Baseline enthält nicht 551 Sätze."
        )

    final_predictions = copy.deepcopy(
        baseline_predictions
    )

    # --------------------------------------------------
    # Tokenizer + Dataset
    # --------------------------------------------------

    tokenizer = (
        BertTokenizer.from_pretrained(
            MODEL_PATH,
            do_lower_case=False
        )
    )

    input_reader = JsonInputReader(
        TYPES_FILE,
        tokenizer,
        max_span_size=MAX_SPAN_SIZE,
        logger=logger
    )

    dataset = input_reader.read(
        DATASET_FILE,
        "test"
    )

    entity_type_mapping = (
        create_entity_type_mapping(
            input_reader
        )
    )

    # --------------------------------------------------
    # Modell
    # --------------------------------------------------

    print(
        "Lade SpERT-Modell ..."
    )

    model = load_model(
        tokenizer,
        input_reader,
        device
    )

    print(
        "Modell geladen."
    )

    print()

    # --------------------------------------------------
    # Dataset Eval-Modus
    # --------------------------------------------------

    dataset.switch_mode(
        Dataset.EVAL_MODE
    )

    data_loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=(
            sampling.collate_fn_padding
        )
    )

    # --------------------------------------------------
    # Ergebnisse
    # --------------------------------------------------

    changed_indices = []
    changed_docs = []
    changed_entities = []
    changed_relations = []

    corrected_total = 0
    skipped_total = 0
    removed_total = 0
    inserted_total = 0
    already_active_total = 0

    # --------------------------------------------------
    # Inferenz
    # --------------------------------------------------

    with torch.no_grad():

        for sentence_index, batch in enumerate(
            tqdm(
                data_loader,
                total=551,
                desc="Boundary+Type"
            )
        ):

            if (
                sentence_index
                not in mappings_by_sentence
            ):
                continue

            batch = util.to_device(
                batch,
                device
            )

            doc = dataset.documents[
                sentence_index
            ]

            (
                pred_entities,
                pred_relations,
                stats
            ) = intervene_sentence(
                model=model,
                batch=batch,
                doc=doc,
                sentence_index=sentence_index,
                mappings=(
                    mappings_by_sentence[
                        sentence_index
                    ]
                ),
                entity_type_mapping=(
                    entity_type_mapping
                ),
                input_reader=input_reader,
                device=device
            )

            corrected_total += (
                stats["corrected"]
            )

            skipped_total += (
                stats["skipped"]
            )

            removed_total += (
                stats["removed"]
            )

            inserted_total += (
                stats["inserted"]
            )

            already_active_total += (
                stats["already_active"]
            )

            changed_indices.append(
                sentence_index
            )

            changed_docs.append(
                doc
            )

            changed_entities.append(
                pred_entities
            )

            changed_relations.append(
                pred_relations
            )

    # --------------------------------------------------
    # Kontrolle
    # --------------------------------------------------

    if (
        corrected_total
        +
        skipped_total
        != len(all_mappings)
    ):

        raise ValueError(
            "Kontrollfehler: corrected + skipped "
            "entspricht nicht der Zahl der Mappings."
        )

    # --------------------------------------------------
    # Neu berechnete Predictions serialisieren
    # --------------------------------------------------

    prediction.store_predictions(
        changed_docs,
        changed_entities,
        changed_relations,
        TEMP_FILE
    )

    with open(
        TEMP_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        changed_json = json.load(f)

    # --------------------------------------------------
    # In Baseline einsetzen
    # --------------------------------------------------

    for position, sentence_index in enumerate(
        changed_indices
    ):

        final_predictions[
            sentence_index
        ] = changed_json[
            position
        ]

    # --------------------------------------------------
    # Speichern
    # --------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            final_predictions,
            f,
            indent=2,
            ensure_ascii=False
        )

    if len(final_predictions) != 551:

        raise ValueError(
            "Finale Predictions enthalten "
            "nicht 551 Sätze."
        )

    # --------------------------------------------------
    # Ausgabe
    # --------------------------------------------------

    print()

    print(
        "========================================"
    )

    print(
        "Boundary+Type Intervention abgeschlossen"
    )

    print(
        "========================================"
    )

    print()

    print(
        "Boundary+Type-Mappings insgesamt:",
        len(all_mappings)
    )

    print(
        "Boundary+Type-Fehler tatsächlich korrigiert:",
        corrected_total
    )

    print(
        "Boundary+Type-Fälle übersprungen:",
        skipped_total
    )

    print()

    print(
        "Falsche Boundary-Spans entfernt:",
        removed_total
    )

    print(
        "Gold-Spans eingesetzt:",
        inserted_total
    )

    print(
        "Gold-Spans vorher bereits aktiv:",
        already_active_total
    )

    print()

    print(
        "Kontrolle corrected + skipped:",
        corrected_total + skipped_total,
        "/",
        len(all_mappings)
    )

    print()

    print(
        "Betroffene Sätze:",
        len(mappings_by_sentence)
    )

    print(
        "Neu berechnete Sätze:",
        len(changed_indices)
    )

    print(
        "Direkt aus Baseline übernommen:",
        551 - len(changed_indices)
    )

    print()

    print(
        "Prediction-Sätze:",
        len(final_predictions)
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