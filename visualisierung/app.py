"""Interaktive Visualisierung gespeicherter SciERC-Ergebnisse von PURE und SpERT."""
from __future__ import annotations

import html
import streamlit as st
from data_loader import (
    INTERVENTIONS, compared_relations, matching_errors, readable_entity,
    readable_relation, records, relation_key, sentence,
)

st.set_page_config(page_title="SciERC · NER- und Relationsfehler", layout="wide")
st.title("SciERC · NER- und Relationsfehler")
st.caption("PURE und SpERT · gespeicherte Testset-Vorhersagen · keine neue Modellinferenz")


def marked_tokens(tokens, entities, changed_entities=(), change_color=None):
    """Hebt alle abgedeckten Tokens hervor, auch bei überlappenden Entity-Spans."""
    n = len(tokens)
    counts=[0]*n
    types=[set() for _ in tokens]
    for ent in entities:
        for i in range(max(0,ent['start']),min(n,ent['end'])):
            counts[i]+=1
            types[i].add(ent['type'])
    changed_tokens = set()
    for ent in changed_entities:
        changed_tokens.update(range(max(0, ent["start"]), min(n, ent["end"])))
    parts=[]
    for i,token in enumerate(tokens):
        label=html.escape(token)
        if counts[i]:
            bg="#eadcff" if counts[i]>1 else (change_color if i in changed_tokens and change_color else "#d8eafe")
            tooltip=html.escape(', '.join(sorted(types[i])),quote=True)
            label=f'<span title="{tooltip}" style="background:{bg};border-radius:4px;padding:2px 1px">{label}</span>'
        parts.append(label)
    st.markdown('<div style="font-size:1.04rem;line-height:2.15">'+' '.join(parts)+'</div>',unsafe_allow_html=True)
    st.caption("Blau = unveränderte Entity · Orange = entfernte/geänderte Entity · Grün = neue/geänderte Entity · Violett = Überlappung.")


def show_entities(ents, tokens):
    if not ents:
        st.info("Keine Entities in dieser Ansicht.")
    else:
        st.dataframe([{"Span": f"{e['start']}–{e['end']} (Ende exklusiv)",
                        "Text und Typ": readable_entity(e,tokens)} for e in ents],
                     use_container_width=True,hide_index=True)


def show_relations(rels,tokens,gold_keys,model):
    if not rels:
        st.info("Keine vorhergesagten Relationen in dieser Ansicht.")
    else:
        st.dataframe([{"Relation":readable_relation(r,tokens),
                       "REL": "TP" if relation_key(r,model) in gold_keys else "FP"}
                      for r in rels],use_container_width=True,hide_index=True)

def entity_id(ent):
    return (ent["start"], ent["end"], ent["type"])


@st.cache_data(show_spinner=False)
def changed_sentence_keys(model, intervention):
    """Verwendet nur gespeicherte Vorhersagen; keine Modellinferenz."""
    result = []
    for rec in records(model):
        before = sentence(model, rec["key"], "Baseline")
        after = sentence(model, rec["key"], intervention)
        entity_change = {entity_id(e) for e in before["entities"]} != {entity_id(e) for e in after["entities"]}
        relation_change = {relation_key(r, model) for r in before["relations"]} != {relation_key(r, model) for r in after["relations"]}
        if entity_change or relation_change:
            result.append(rec["key"])
    return result


model=st.sidebar.selectbox("Modell",["PURE","SpERT"])
intervention=st.sidebar.selectbox("Intervention",INTERVENTIONS)
all_records=records(model)
only_changed=st.sidebar.checkbox("Nur Sätze mit Änderungen", value=True, help="Zeigt Sätze mit veränderten Entity- oder Relationsvorhersagen.")
search=st.sidebar.text_input("Satzsuche (optional)",placeholder="z. B. compounds oder X96-1059")
matching=[r for r in all_records if search.lower() in r['label'].lower() or search.lower() in r['identifier'].lower()] if search else all_records
if only_changed:
    relevant=set(changed_sentence_keys(model, intervention))
    matching=[r for r in matching if r["key"] in relevant]
if not matching:
    st.warning("Keine passenden Sätze gefunden. Bitte Suchtext ändern oder den Filter ‚Nur Sätze mit Änderungen‘ ausschalten.")
    st.stop()
chosen=st.sidebar.selectbox("SciERC-Satz",matching,format_func=lambda r:r['label'])
base=sentence(model,chosen['key'],"Baseline")
fixed=sentence(model,chosen['key'],intervention)
gold=sentence(model,chosen['key'],"Gold")
comparison=compared_relations(base,fixed,gold,model)

st.subheader("Ausgewählter Satz")
st.write(' '.join(chosen['tokens']))
st.caption(f"{model} · {chosen['identifier']} · Satzindex {chosen['sentence_index']}")

st.subheader("Entity-Spans im Text")
old_set={entity_id(e) for e in base["entities"]}
new_set={entity_id(e) for e in fixed["entities"]}
removed_entities=[e for e in base["entities"] if entity_id(e) not in new_set]
added_entities=[e for e in fixed["entities"] if entity_id(e) not in old_set]
left,middle,right=st.columns(3)
for col,title,content,changes,color in [(left,"Gold-Annotation",gold,[],None),
                                        (middle,"Baseline",base,removed_entities,"#ffe0b2"),
                                        (right,f"Nach {intervention}",fixed,added_entities,"#bcebc4")]:
    with col:
        st.markdown(f"**{title}**")
        marked_tokens(content['tokens'],content['entities'],changes,color)
        with st.expander(f"Entity-Liste ({len(content['entities'])})"):
            show_entities(content['entities'],content['tokens'])

with st.expander("NER-Fehlerklassifikation der Baseline anzeigen"):
    errors=matching_errors(model,chosen)
    if errors:
        st.dataframe([{"Fehlerart":r.get("error_type",""),
                       "Gold":r.get("gold_text",""),
                       "Vorhersage":r.get("pred_text",""),
                       "Gold-Typ":r.get("gold_type",""),
                       "Vorhersage-Typ":r.get("pred_type","")} for r in errors],
                     use_container_width=True,hide_index=True)
    else:
        st.info("Für diesen Satz wurden keine Fehlerzeilen gefunden.")

st.subheader("Relationen: Vorher und Nachher")
c1,c2,c3=st.columns(3)
for col,heading,score in [(c1,"REL-TP",(comparison['old_tp'],comparison['new_tp'])),
                          (c2,"REL-FP",(comparison['old_fp'],comparison['new_fp'])),
                          (c3,"REL-FN",(comparison['old_fn'],comparison['new_fn']))]:
    col.metric(heading,str(score[1]),delta=f"{score[1]-score[0]:+d} gegenüber Baseline",delta_color="off")
d_tp=comparison["new_tp"]-comparison["old_tp"]
d_fp=comparison["new_fp"]-comparison["old_fp"]
d_fn=comparison["new_fn"]-comparison["old_fn"]
if any((d_tp,d_fp,d_fn)):
    st.info(f"**Veränderung durch {intervention} in diesem Satz:** "
            f"{d_tp:+d} korrekte Relationen (TP), {d_fp:+d} falsche Relationen (FP), "
            f"{d_fn:+d} fehlende Gold-Relationen (FN). "
            "Positive FP-/FN-Werte bedeuten mehr Fehler, negative weniger.")
elif removed_entities or added_entities:
    st.info("Die Entity-Vorhersagen haben sich geändert; die REL-Zählwerte dieses Satzes bleiben gleich.")
else:
    st.caption("In diesem Satz unterscheiden sich die gespeicherten Vorhersagen nicht.")
st.caption("Die Zahlen beziehen sich nur auf den ausgewählten Satz und verwenden REL (ohne Entity-Typen).")

col_before,col_after=st.columns(2)
with col_before:
    st.markdown("**Baseline-Relationen**")
    show_relations(base['relations'],base['tokens'],comparison['gold_keys'],model)
with col_after:
    st.markdown(f"**Nach {intervention}**")
    show_relations(fixed['relations'],fixed['tokens'],comparison['gold_keys'],model)

with st.expander("Welche Relationen wurden hinzugefügt oder entfernt?"):
    for label,rels in [("Neu hinzugefügt",comparison['added']),
                       ("Entfernt",comparison['removed'])]:
        st.markdown(f"**{label}: {len(rels)}**")
        if rels:
            st.write('\n\n'.join('• '+readable_relation(r,base['tokens']) for r in rels))
    st.caption(f"Unveränderte Relationen: {len(comparison['unchanged'])}. ")

st.info("Diese Anwendung zeigt ausschließlich zuvor gespeicherte Modellvorhersagen. "
        "Das Auswählen einer Intervention verändert keine Entities live und führt PURE/SpERT nicht neu aus. "
        "Bei PURE werden dokumentweite inklusive Spanpositionen in satzlokale exklusive Positionen umgerechnet; "
        "bei SpERT sind die Positionen bereits satzlokal und endexklusiv.")
