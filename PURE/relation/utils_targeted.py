import json
import logging
import os

from shared.data_structures import Dataset


logger = logging.getLogger("root")


# --------------------------------------------------
# Sample-ID wieder zerlegen
# --------------------------------------------------

def decode_sample_id(sample_id):

    doc_sent = sample_id.split("::")[0]

    pair = sample_id.split("::")[1]

    pair = pair.split("-")

    sub = (
        int(pair[0][1:-1].split(",")[0]),
        int(pair[0][1:-1].split(",")[1])
    )

    obj = (
        int(pair[1][1:-1].split(",")[0]),
        int(pair[1][1:-1].split(",")[1])
    )

    return doc_sent, sub, obj


# --------------------------------------------------
# Baseline-Paare laden
# --------------------------------------------------

def lade_baseline_signaturen(baseline_file):
    """
    Lädt alle Entity-Paare aus der ursprünglichen
    Baseline-Entity-Datei.

    Wichtig:
    Neben dem Span wird auch der Entity-Typ gespeichert.

    Dadurch können wir später auch Type-Interventionen
    erkennen.
    """

    baseline_data = Dataset(baseline_file)

    signaturen = set()

    for doc in baseline_data:

        for sent in doc:

            sent_ner = sent.predicted_ner

            for x in range(len(sent_ner)):

                for y in range(len(sent_ner)):

                    if x == y:
                        continue

                    sub = sent_ner[x]
                    obj = sent_ner[y]

                    signatur = (
                        doc._doc_key,
                        sent.sentence_ix,

                        sub.span.start_doc,
                        sub.span.end_doc,
                        sub.label,

                        obj.span.start_doc,
                        obj.span.end_doc,
                        obj.label
                    )

                    signaturen.add(signatur)

    return signaturen


# --------------------------------------------------
# Gezielte Relation-Daten erzeugen
# --------------------------------------------------

def generate_relation_data(
    entity_data,
    use_gold=False,
    context_window=0
):
    """
    Erzeugt Relationsbeispiele wie PURE.

    Wenn die Umgebungsvariable
    PURE_BASELINE_ENTITY_FILE gesetzt ist,
    werden aber nur Entity-Paare behalten,
    deren Kombination gegenüber der Baseline
    verändert oder neu ist.
    """

    logger.info(
        "Generate TARGETED relation data from %s",
        entity_data
    )

    data = Dataset(entity_data)


    # --------------------------------------------------
    # Baseline-Datei aus Umgebungsvariable holen
    # --------------------------------------------------

    baseline_file = os.environ.get(
        "PURE_BASELINE_ENTITY_FILE"
    )

    baseline_signaturen = set()

    if baseline_file:

        logger.info(
            "Compare with baseline entity file: %s",
            baseline_file
        )

        baseline_signaturen = (
            lade_baseline_signaturen(
                baseline_file
            )
        )

        logger.info(
            "#baseline pair signatures: %d",
            len(baseline_signaturen)
        )


    nner = 0
    nrel = 0

    max_sentsample = 0

    samples = []

    alle_paare = 0
    uebersprungene_paare = 0
    neue_paare = 0


    # --------------------------------------------------
    # Dokumente durchgehen
    # --------------------------------------------------

    for doc in data:

        for i, sent in enumerate(doc):

            sent_samples = []

            nner += len(sent.ner)
            nrel += len(sent.relations)


            # --------------------------------------------------
            # Gold oder predicted entities?
            # --------------------------------------------------

            if use_gold:

                sent_ner = sent.ner

            else:

                sent_ner = sent.predicted_ner


            # --------------------------------------------------
            # Gold Relations vorbereiten
            # --------------------------------------------------

            gold_rel = {}

            for rel in sent.relations:

                gold_rel[
                    rel.pair
                ] = rel.label


            # --------------------------------------------------
            # Satzinformationen
            # --------------------------------------------------

            sent_start = 0
            sent_end = len(sent.text)

            tokens = sent.text


            # --------------------------------------------------
            # Optionaler Kontext
            # --------------------------------------------------

            if context_window > 0:

                add_left = (
                    context_window
                    - len(sent.text)
                ) // 2

                add_right = (
                    context_window
                    - len(sent.text)
                ) - add_left


                j = i - 1

                while j >= 0 and add_left > 0:

                    context_to_add = (
                        doc[j].text[-add_left:]
                    )

                    tokens = (
                        context_to_add
                        + tokens
                    )

                    add_left -= len(
                        context_to_add
                    )

                    sent_start += len(
                        context_to_add
                    )

                    sent_end += len(
                        context_to_add
                    )

                    j -= 1


                j = i + 1

                while (
                    j < len(doc)
                    and add_right > 0
                ):

                    context_to_add = (
                        doc[j].text[:add_right]
                    )

                    tokens = (
                        tokens
                        + context_to_add
                    )

                    add_right -= len(
                        context_to_add
                    )

                    j += 1


            # --------------------------------------------------
            # Entity-Paare erzeugen
            # --------------------------------------------------

            for x in range(len(sent_ner)):

                for y in range(len(sent_ner)):

                    if x == y:
                        continue

                    sub = sent_ner[x]
                    obj = sent_ner[y]

                    alle_paare += 1


                    # ------------------------------------------
                    # Signatur dieses Entity-Paars
                    # ------------------------------------------

                    signatur = (
                        doc._doc_key,
                        sent.sentence_ix,

                        sub.span.start_doc,
                        sub.span.end_doc,
                        sub.label,

                        obj.span.start_doc,
                        obj.span.end_doc,
                        obj.label
                    )


                    # ------------------------------------------
                    # Wenn exakt dieses Paar bereits
                    # in der Baseline existierte,
                    # müssen wir es NICHT erneut berechnen.
                    # ------------------------------------------

                    if (
                        baseline_file
                        and signatur
                        in baseline_signaturen
                    ):

                        uebersprungene_paare += 1

                        continue


                    neue_paare += 1


                    # ------------------------------------------
                    # Gold-Label bestimmen
                    # ------------------------------------------

                    label = gold_rel.get(
                        (
                            sub.span,
                            obj.span
                        ),
                        "no_relation"
                    )


                    # ------------------------------------------
                    # PURE Sample erzeugen
                    # ------------------------------------------

                    sample = {}

                    sample["docid"] = (
                        doc._doc_key
                    )

                    sample["id"] = (
                        "%s@%d::(%d,%d)-(%d,%d)"
                        % (
                            doc._doc_key,
                            sent.sentence_ix,

                            sub.span.start_doc,
                            sub.span.end_doc,

                            obj.span.start_doc,
                            obj.span.end_doc
                        )
                    )

                    sample["relation"] = label


                    sample["subj_start"] = (
                        sub.span.start_sent
                        + sent_start
                    )

                    sample["subj_end"] = (
                        sub.span.end_sent
                        + sent_start
                    )

                    sample["subj_type"] = (
                        sub.label
                    )


                    sample["obj_start"] = (
                        obj.span.start_sent
                        + sent_start
                    )

                    sample["obj_end"] = (
                        obj.span.end_sent
                        + sent_start
                    )

                    sample["obj_type"] = (
                        obj.label
                    )


                    sample["token"] = tokens

                    sample["sent_start"] = (
                        sent_start
                    )

                    sample["sent_end"] = (
                        sent_end
                    )


                    sent_samples.append(
                        sample
                    )


            max_sentsample = max(
                max_sentsample,
                len(sent_samples)
            )

            samples += sent_samples


    # --------------------------------------------------
    # Statistik
    # --------------------------------------------------

    logger.info(
        "All intervention pairs: %d",
        alle_paare
    )

    logger.info(
        "Unchanged baseline pairs skipped: %d",
        uebersprungene_paare
    )

    logger.info(
        "Pairs requiring new inference: %d",
        neue_paare
    )

    logger.info(
        "#samples: %d, max #sent.samples: %d",
        len(samples),
        max_sentsample
    )


    return data, samples, nrel