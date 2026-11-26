"""Smoke-Tests mit den in der Abgabe enthaltenen gespeicherten Daten."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data_loader import records, sentence, compared_relations, INTERVENTIONS, matching_errors


class DataChecks(unittest.TestCase):
    def test_catalogues(self):
        self.assertEqual(len(records('SpERT')),551)
        self.assertEqual(len({r['identifier'] for r in records('PURE')}),100)
        self.assertEqual(len(records('PURE')),551)

    def test_all_interventions_can_be_read(self):
        for model in ('PURE','SpERT'):
            sample=records(model)
            for inv in INTERVENTIONS:
                for rec in (sample[0],sample[20],sample[-1]):
                    b=sentence(model,rec['key'],'Baseline')
                    g=sentence(model,rec['key'],'Gold')
                    f=sentence(model,rec['key'],inv)
                    self.assertEqual(b['tokens'],f['tokens'])
                    self.assertEqual(b['tokens'],g['tokens'])
                    for view in (b,f,g):
                        for ent in view['entities']:
                            self.assertTrue(0 <= ent['start'] < ent['end'] <= len(view['tokens']))
                    result=compared_relations(b,f,g,model)
                    for key in ('old_tp','new_tp','old_fp','new_fp','old_fn','new_fn'):
                        self.assertGreaterEqual(result[key],0)

    def test_baseline_stable_when_no_type_rel_changes(self):
        # Im SpERT-Type-Experiment ändern sich die REL-Vorhersagen nicht.
        for rec in records('SpERT'):
            b=sentence('SpERT',rec['key'],'Baseline')
            f=sentence('SpERT',rec['key'],'Type')
            c=compared_relations(b,f,sentence('SpERT',rec['key'],'Gold'),'SpERT')
            self.assertFalse(c['added'] or c['removed'])

    def test_thesis_relation_totals(self):
        expected={
            'PURE': {'Baseline':(469,505,485),'Boundary':(536,438,415),
                     'Boundary + Type':(500,474,457),'Type':(472,502,487),
                     'Missing':(556,418,586),'Spurious':(469,505,316)},
            'SpERT': {'Baseline':(494,480,406),'Boundary':(550,424,348),
                      'Boundary + Type':(504,470,393),'Type':(494,480,406),
                      'Missing':(565,409,496),'Spurious':(494,480,280)}
        }
        for model, scenarios in expected.items():
            for inv, target in scenarios.items():
                tp=fn=fp=0
                for rec in records(model):
                    b=sentence(model,rec['key'],'Baseline')
                    current=sentence(model,rec['key'],inv)
                    gold=sentence(model,rec['key'],'Gold')
                    report=compared_relations(b,current,gold,model)
                    tp+=report['new_tp']; fn+=report['new_fn']; fp+=report['new_fp']
                self.assertEqual((tp,fn,fp),target,(model,inv))

    def test_error_lookup(self):
        self.assertTrue(matching_errors('SpERT',records('SpERT')[0]))
        self.assertTrue(matching_errors('PURE',records('PURE')[0]))


if __name__=='__main__':
    unittest.main()
