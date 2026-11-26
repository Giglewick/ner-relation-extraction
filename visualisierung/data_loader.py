"""Leseadapter für die gespeicherten PURE-/SpERT-Vorhersagen (keine Modellinferenz)."""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTERVENTIONS = ("Boundary", "Boundary + Type", "Type", "Missing", "Spurious")
PURE_FILES = {
    "Boundary": "predictions_pure_boundary_fixed.json",
    "Boundary + Type": "predictions_pure_boundary_and_type_fixed.json",
    "Type": "predictions_pure_type_fixed.json",
    "Missing": "predictions_pure_missing_fixed.json",
    "Spurious": "predictions_pure_spurious_fixed.json",
}
SPERT_FILES = {
    "Boundary": "predictions_spert_boundary_fixed_pure_matching.json",
    "Boundary + Type": "predictions_spert_boundary_type_fixed_pure_matching.json",
    "Type": "predictions_spert_type_fixed_pure_matching.json",
    "Missing": "predictions_spert_missing_fixed_pure_matching.json",
    "Spurious": "predictions_spert_spurious_fixed_pure_matching.json",
}


def read_json(path: Path):
    """Unterstützt normale JSON-Arrays und PUREs JSON-Lines-Dokumente."""
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


@lru_cache(maxsize=24)
def dataset(model: str, intervention: str = "Baseline") -> list[dict]:
    if model == "SpERT":
        if intervention == "Gold":
            path = ROOT / "SpERT/data/datasets/scierc/scierc_test.json"
        elif intervention == "Baseline":
            path = ROOT / "SpERT/data/log/scierc_eval/2026-09-04_15:17:22.959488/predictions_test_epoch_0.json"
        else:
            path = ROOT / "SpERT/analysis_spert/results" / SPERT_FILES[intervention]
        return read_json(path)
    if model == "PURE":
        if intervention == "Baseline" or intervention == "Gold":
            path = ROOT / "PURE/analysis_pure/results/predictions_pure_baseline.json"
        else:
            path = ROOT / "PURE/analysis_pure/results" / PURE_FILES[intervention]
        return read_json(path)
    raise ValueError(model)


@lru_cache(maxsize=8)
def error_rows(model: str) -> list[dict]:
    path = (ROOT / "PURE/analysis_pure/results/entity_errors_pure.csv" if model == "PURE"
            else ROOT / "SpERT/analysis_spert/results/entity_errors_spert_pure_matching.csv")
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def records(model: str) -> list[dict]:
    """Satzkatalog mit stabilen Positionen innerhalb der gespeicherten Daten."""
    if model == "SpERT":
        gold = dataset("SpERT", "Gold")
        return [dict(key=i, label=f"Satz {i} · {' '.join(row['tokens'])[:92]}",
                     tokens=row['tokens'], identifier=row.get('orig_id', str(i)),
                     sentence_index=i) for i, row in enumerate(gold)]
    out = []
    for di, doc in enumerate(dataset("PURE")):
        for si, tokens in enumerate(doc["sentences"]):
            out.append(dict(key=(di,si), label=f"{doc['doc_key']} · Satz {si} · {' '.join(tokens)[:75]}",
                            tokens=tokens, identifier=doc['doc_key'], sentence_index=si))
    return out


def _pure_sentence(doc: dict, sentence_index: int, gold: bool) -> dict:
    # PUREs Spans sind dokumentweit, inklusive Endposition; zur Anzeige lokalisieren.
    offset = sum(len(s) for s in doc["sentences"][:sentence_index])
    tokens = doc["sentences"][sentence_index]
    ner_key = "ner" if gold else "predicted_ner"
    rel_key = "relations" if gold else "predicted_relations"
    entities = [dict(start=int(s)-offset, end=int(e)-offset+1, type=t)
                for s,e,t in doc[ner_key][sentence_index]]
    relations = []
    for s1,e1,s2,e2,t in doc[rel_key][sentence_index]:
        relations.append(dict(head=(int(s1)-offset,int(e1)-offset+1),
                              tail=(int(s2)-offset,int(e2)-offset+1), type=t))
    return dict(tokens=tokens, entities=entities, relations=relations)


def _spert_sentence(item: dict) -> dict:
    entities = [dict(start=int(e['start']),end=int(e['end']),type=e['type'])
                for e in item['entities']]
    relations=[]
    for r in item['relations']:
        h,t=entities[int(r['head'])],entities[int(r['tail'])]
        relations.append(dict(head=(h['start'],h['end']),
                              tail=(t['start'],t['end']),type=r['type']))
    return dict(tokens=item['tokens'],entities=entities,relations=relations)


def sentence(model: str, key, intervention: str = "Baseline") -> dict:
    if model == "PURE":
        di,si=key
        return _pure_sentence(dataset("PURE",intervention)[di],si,intervention == "Gold")
    return _spert_sentence(dataset("SpERT",intervention)[key])


def matching_errors(model: str, rec: dict) -> list[dict]:
    rows=error_rows(model)
    if model == "PURE":
        return [r for r in rows if r.get('doc_key') == rec['identifier']
                and r.get('sentence_index') == str(rec['sentence_index'])]
    return [r for r in rows if r.get('sentence_index') == str(rec['sentence_index'])]


def relation_key(rel: dict, model: str = "SpERT") -> tuple:
    """REL: Entity-Spans und Relationstyp; symmetrische Relationen richtungsunabhängig."""
    ty=rel['type'].lower().replace('_','-')
    h,t=rel['head'],rel['tail']
    if model == 'SpERT' and ty in ('compare','conjunction') and t < h:
        h,t=t,h
    return h,t,ty


def compared_relations(baseline: dict, corrected: dict, gold: dict, model: str = "SpERT") -> dict:
    old={relation_key(r,model): r for r in baseline['relations']}
    new={relation_key(r,model): r for r in corrected['relations']}
    correct={relation_key(r,model) for r in gold['relations']}
    return dict(added=[new[k] for k in sorted(new.keys()-old.keys())],
                removed=[old[k] for k in sorted(old.keys()-new.keys())],
                unchanged=[new[k] for k in sorted(new.keys() & old.keys())],
                old_tp=len(old.keys() & correct), new_tp=len(new.keys() & correct),
                old_fp=len(old.keys()-correct),new_fp=len(new.keys()-correct),
                old_fn=len(correct-old.keys()),new_fn=len(correct-new.keys()),
                gold_keys=correct)


def readable_entity(ent: dict, tokens: list[str]) -> str:
    s,e=ent['start'],ent['end']
    return ' '.join(tokens[s:e]) + f" ({ent['type']})"


def readable_relation(rel: dict, tokens: list[str]) -> str:
    s1,e1=rel['head'];s2,e2=rel['tail']
    return f"{' '.join(tokens[s1:e1])}  →  {rel['type']}  →  {' '.join(tokens[s2:e2])}"
