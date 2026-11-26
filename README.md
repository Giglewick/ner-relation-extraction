# NER Errors and Relation Extraction — Bachelor's Thesis

**Natural Language Processing | Python | PURE | SpERT | SciERC | Streamlit**

This repository presents the **source code and aggregate results** from a bachelor's thesis at FernUniversität in Hagen. The project investigates how mistakes in *Named Entity Recognition* (NER) are associated with errors in *Relation Extraction* (RE), and how correcting specific NER error categories changes RE performance.

## Research questions and method

Two pre-trained entity/relation extraction systems were evaluated on the **SciERC test set**:

- **PURE**: a pipeline that predicts entities and then relations.
- **SpERT**: a joint entity and relation extraction architecture.

The analysis compares predictions against gold annotations, links NER and RE errors, and then applies five targeted, gold-informed NER interventions without retraining model weights:

1. **Boundary:** correct predicted entity span boundaries.
2. **Boundary + Type:** correct both boundaries and entity type.
3. **Type:** correct entity type alone.
4. **Missing:** add missed gold entities.
5. **Spurious:** remove predicted entities that are not gold entities.

Relation-level precision/recall/F1 is then compared with the original predictions. These *oracle-style interventions* indicate the potential benefit of correcting specific errors; they do not represent a new trained model.

## Results (REL-F1, exact entity spans; relation type considered)

| Intervention | PURE F1 (%) | SpERT F1 (%) |
| --- | ---: | ---: |
| Baseline | 48.65 | 52.72 |
| Boundary | 55.69 | 58.76 |
| Boundary + Type | 51.79 | 53.87 |
| Type | 48.84 | 52.72 |
| Missing | 52.55 | 55.53 |
| Spurious | 53.33 | 56.52 |

**Main observation:** correcting entity boundaries produced the largest REL-F1 gain for both models (**PURE +7.04 percentage points; SpERT +6.04 pp**). Corrections to entity types alone produced little or no gain in this metric. See [`results/rel_f1_summary.csv`](results/rel_f1_summary.csv) for the aggregate counts and scores.

## My contributions

- Implemented Python scripts to identify and classify named entity recognition (NER) and relation extraction (RE) errors.
- Linked entity-level errors to relation-level errors to analyze their relationship.
- Implemented and evaluated five targeted, gold-informed NER interventions for PURE and SpERT using existing pre-trained models.
- Compared the changes in relation extraction performance with the original model predictions.
- Created an interactive Streamlit visualization to inspect entity spans and relation predictions before and after the interventions.

## Interactive visualization

The Streamlit application displays SciERC sentences with gold annotations, baseline predictions, and predictions after a selected intervention. Entity spans and changes in relation-level true positives, false positives, and false negatives are shown side by side.

![Streamlit screenshot showing a boundary intervention in PURE](assets/streamlit_boundary.png)

*Example: Boundary intervention in PURE, shown using stored SciERC predictions. The public repository contains the visualization code, but not the underlying sentence-level data needed to run it directly.*

## Repository structure

- `PURE/analysis_pure/`: scripts to classify entity/relation errors, link them, and construct/evaluate interventions.
- `SpERT/analysis_spert/`: corresponding analysis, mapping, evaluation, and intervention scripts.
- `PURE/entity/`, `PURE/relation/`, `PURE/run_relation_targeted.py`: PURE-specific model integration and changes.
- `SpERT/configs/`: configuration used with the upstream SpERT system.
- `visualisierung/`: Streamlit app source for inspecting stored predictions sentence by sentence.
- `patches/`: documented source modification.
- `results/`: aggregate results only; no SciERC abstracts or per-sentence predictions.
- `licenses/`: upstream PURE and SpERT MIT licenses.

## Running the code and limitations

**This public repository is a source-code portfolio, not a self-contained reproduction package.** The SciERC text/annotation files, per-sentence model predictions, pre-trained checkpoints, and other original repository components have intentionally **not** been included. Some research scripts also retain paths from the JupyterHub research environment. Therefore, the analysis scripts, `verify_thesis_tables.py`, Streamlit application, and the full model interventions **cannot run directly from this public copy alone**.

For a complete reproduction, obtain the SciERC data from the [official project page](https://nlp.cs.washington.edu/sciIE/) under its applicable terms; use the linked original implementations and compatible checkpoints; and reproduce the input/output paths documented in the source. The full scientific submission includes the recorded inputs and outputs separately, but is **not** part of this public repository.

The Streamlit source illustrates how gold annotations and saved entity/relation predictions are visualized. In the complete submission, the app reads the stored data using:

```bash
python -m pip install -r visualisierung/requirements.txt
python -m streamlit run visualisierung/app.py
```

These commands work **only with the necessary data files present**. No public app hosting is claimed.

## Original projects and attribution

- [PURE — Zhong & Chen (2021)](https://github.com/princeton-nlp/PURE), MIT License, original commit used: `b1e9cad39bec10eb3c355dc5a8e4e75dd0afebf5`.
- [SpERT — Eberts & Ulges (2020)](https://github.com/lavis-nlp/spert), MIT License, original commit used: `3f4ab22857f9ca0d96b582084a2a0ceb3e9826f9`.
- [SciERC — Luan et al. (2018)](https://nlp.cs.washington.edu/sciIE/), original dataset and annotations.

Where included code originates from or modifies PURE or SpERT, copyright and license notices from the corresponding original project are retained in `licenses/`. No license for the author's original code is granted by the presence of these upstream licenses.
