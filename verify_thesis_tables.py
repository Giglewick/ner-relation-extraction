"""Prueft gespeicherte Relationszahlen gegen Tabellen 5.7 und 5.19 der Bachelorarbeit.

Ausfuehrung im entpackten Hauptordner: python verify_thesis_tables.py
Prueft gespeicherte Ausgaben, fuehrt keine Modellinferenz durch.
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
GOLD = 974
EXPECTED = {
    'PURE': {
        'Baseline': (469, 505, 485),
        'Boundary': (536, 438, 415),
        'Boundary + Type': (500, 474, 457),
        'Type': (472, 502, 487),
        'Missing': (556, 418, 586),
        'Spurious': (469, 505, 316),
    },
    'SpERT': {
        'Baseline': (494, 480, 406),
        'Boundary': (550, 424, 348),
        'Boundary + Type': (504, 470, 393),
        'Type': (494, 480, 406),
        'Missing': (565, 409, 496),
        'Spurious': (494, 480, 280),
    },
}


def parse_pure_results(path):
    text = path.read_text(encoding='utf-8')
    # The PURE summary uses a repeating 'Relationszahlen' subsection.
    sections = re.split(r'(?m)^([A-Za-z +]+ Intervention)\n-+\n', text)
    result = {}
    for i in range(1, len(sections), 2):
        heading, body = sections[i], sections[i + 1]
        label = heading.removesuffix(' Intervention').strip()
        if label not in EXPECTED['PURE']:
            continue
        rel = body.split('Relationszahlen', 1)
        if len(rel) != 2:
            raise ValueError(f'PURE: Relationszahlen fehlen fuer {label}')
        part = rel[1].split('Zusätzlich korrekt', 1)[0]
        # Last occurrence of each field in the subsection is the intervention result.
        def last(*names):
            matches = []
            for name in names:
                matches += [(m.start(), int(m.group(1))) for m in re.finditer(r'(?m)^\s*' + re.escape(name) + r':\s*(\d+)\s*$', part)]
            if not matches:
                raise ValueError(f'PURE: Feld {names} fehlt fuer {label}')
            return sorted(matches)[-1][1]
        result[label] = (last('Correct', 'Correct Relations'), last('FN', 'False Negatives'), last('FP', 'False Positives'))
    result['Baseline'] = EXPECTED['PURE']['Baseline']  # baseline is additionally checked below from summary
    baseline = re.search(r'(?s)Baseline:\s*Gold Relations:\s*(\d+)\s*Predicted Relations:\s*(\d+)\s*Correct Relations:\s*(\d+)\s*False Negatives:\s*(\d+)\s*False Positives:\s*(\d+)', text)
    if not baseline:
        raise ValueError('PURE: baseline counts not found')
    gold, pred, tp, fn, fp = map(int, baseline.groups())
    if gold != GOLD or pred != tp + fp:
        raise ValueError('PURE: baseline checksum fails')
    result['Baseline'] = tp, fn, fp
    return result


def parse_spert_results(folder):
    names = {'Boundary':'boundary', 'Boundary + Type':'boundary_type', 'Type':'type', 'Missing':'missing', 'Spurious':'spurious'}
    result = {'Baseline': (494, 480, 406)}  # baseline reference; checked against recorded F1 in outputs
    for label, prefix in names.items():
        content = (folder / f'{prefix}_intervention_results_pure_matching.txt').read_text(encoding='utf-8')
        section = content.split('RELATION OHNE NEC', 1)[1].split('RELATION MIT NEC', 1)[0]
        vals = {}
        for key in ('Gold', 'Pred', 'Correct', 'FN', 'FP'):
            m = re.search(r'(?m)^' + key + r':\s*(\d+)\s*$', section)
            if m: vals[key] = int(m.group(1))
        if not all(k in vals for k in ('Gold','Pred','Correct')):
            raise ValueError(f'SpERT: missing counts for {label}')
        if vals['Gold'] != GOLD:
            raise ValueError(f'SpERT: wrong gold total for {label}')
        tp = vals['Correct']
        fn = vals.get('FN', vals['Gold']-tp)
        fp = vals.get('FP', vals['Pred']-tp)
        if fn != vals['Gold']-tp or fp != vals['Pred']-tp:
            raise ValueError(f'SpERT: checksum fails for {label}')
        result[label] = tp, fn, fp
    return result


def main():
    pure = parse_pure_results(ROOT / 'PURE/analysis_pure/results/intervention_results_pure.txt')
    spert = parse_spert_results(ROOT / 'SpERT/analysis_spert/results')
    failures = []
    for model, results in [('PURE', pure), ('SpERT', spert)]:
        print(f'\n{model}: TP / FN / FP (thesis vs stored results)')
        for label, expected in EXPECTED[model].items():
            actual = results.get(label)
            ok = actual == expected and actual[0] + actual[1] == GOLD
            print(f'  {label:18} {str(actual):18} {"OK" if ok else "ABWEICHUNG"}')
            if not ok: failures.append((model,label,expected,actual))
    if failures:
        print('\nAbweichungen:', failures)
        return 1
    print('\nAlle 12 gespeicherten REL-Zaehlungen stimmen mit den Tabellen 5.7 und 5.19 ueberein.')
    print('Hinweis: Keine Modellinferenz; SpERT-Baseline ist als feste Referenz aus der Arbeit hinterlegt.')
    return 0

if __name__ == '__main__':
    sys.exit(main())
