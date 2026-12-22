import json
import unittest
from copy import deepcopy
from pathlib import Path
from gags_vic_integrated_assessment import integrate_assessment, digest, export_integrated_json
ROOT=Path(__file__).resolve().parent
class TestIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fin=json.loads((ROOT/'example_financial_report.json').read_text())
        cls.market=json.loads((ROOT/'example_market_report.json').read_text())
    def test_missing_reports(self):
        r=integrate_assessment(self.fin)
        self.assertEqual(len([x for x in r['issues'] if 'report missing' in x]),3)
        self.assertTrue(r['gate'].startswith(('VALIDATE','REVISE')))
    def test_hash(self):
        r=integrate_assessment(self.fin)
        self.assertEqual(r['assessment_sha256'],digest({k:v for k,v in r.items() if k!='assessment_sha256'}))
    def test_tampered_financial(self):
        x=deepcopy(self.fin);x['inputs']['price']=1
        with self.assertRaisesRegex(ValueError,'integrity'):integrate_assessment(x)
    def test_tampered_market(self):
        x=deepcopy(self.market);x['evidence'][0]['claim']='altered'
        with self.assertRaisesRegex(ValueError,'integrity'):integrate_assessment(self.fin,x)
    def test_mismatched_product(self):
        x=deepcopy(self.market);x['product']='Other'
        with self.assertRaisesRegex(ValueError,'product mismatch'):integrate_assessment(self.fin,x)
    def test_lineage(self):
        x=deepcopy(self.market);x['linked_financial_inputs_sha256']='wrong'
        with self.assertRaisesRegex(ValueError,'different financial inputs'):integrate_assessment(self.fin,x)
    def test_reconciliation_without_market(self):
        x={'schema_version':'gags-vic-reconciliation-1.0','product':self.fin['product']}
        x['assessment_sha256']=digest(x)
        with self.assertRaisesRegex(ValueError,'requires market'):integrate_assessment(self.fin,reconciliation=x)
    def test_competition_integrity(self):
        x={'schema_version':'gags-vic-competitive-1.0','product':self.fin['product'],'coverage':{'competitors':2,'independently_checked_comparable_prices':1}}
        x['assessment_sha256']=digest(x)
        self.assertTrue(integrate_assessment(self.fin,competition=x)['modules']['competition']['present'])
        x['coverage']['competitors']=5
        with self.assertRaisesRegex(ValueError,'integrity'):integrate_assessment(self.fin,competition=x)
    def test_json_export(self):
        r=integrate_assessment(self.fin)
        self.assertEqual(json.loads(export_integrated_json(r))['product'],self.fin['product'])
if __name__=='__main__':unittest.main()
