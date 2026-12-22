import unittest
from copy import deepcopy
from dataclasses import asdict
from gags_venture_viability import VentureInputs, evaluate_venture
from gags_vic_market_intelligence import MarketEvidence, assess_market_evidence
from gags_vic_assumption_validation import reconcile_assumptions, export_reconciliation_json

class TestAssumptionValidation(unittest.TestCase):
    def setUp(self):
        self.fin = evaluate_venture(VentureInputs(name='Demo', currency='NGN'))
        self.ev = [MarketEvidence('p1','price','paid_order','Observed monthly fee','invoice-1','2026-11-01','transactional',1,25000,'NGN'),
                   MarketEvidence('c1','cost','supplier_quote','Cost per customer','quote-1','2026-11-01','primary',1,9000,'NGN')]
        self.market = assess_market_evidence('Demo',self.ev)
    def test_empty_links(self):
        r=reconcile_assumptions(self.fin,self.market,[],as_of='2026-11-19')
        self.assertEqual(len(r['assumption_coverage']['unlinked']),8)
    def test_match(self):
        r=reconcile_assumptions(self.fin,self.market,[{'assumption':'price','evidence_id':'p1','relation':'supports','comparable':True}],as_of='2026-11-19')
        self.assertFalse(r['findings'][0]['numeric_check']['outside_tolerance'])
    def test_conflict(self):
        market=assess_market_evidence('Demo',[MarketEvidence('p1','price','paid_order','Fee','invoice','2026-11-01','transactional',1,10000,'NGN')])
        r=reconcile_assumptions(self.fin,market,[{'assumption':'price','evidence_id':'p1','relation':'supports','comparable':True}],as_of='2026-11-19')
        self.assertEqual(r['conflict_count'],1)
        self.assertTrue(r['findings'][0]['issues'])
    def test_wrong_currency_blocks_numeric(self):
        market=assess_market_evidence('Demo',[MarketEvidence('p1','price','paid_order','Fee','invoice','2026-11-01','transactional',1,25000,'USD')])
        r=reconcile_assumptions(self.fin,market,[{'assumption':'price','evidence_id':'p1','relation':'supports','comparable':True}],as_of='2026-11-19')
        self.assertIsNone(r['findings'][0]['numeric_check'])
    def test_wrong_dimension(self):
        with self.assertRaises(ValueError): reconcile_assumptions(self.fin,self.market,[{'assumption':'price','evidence_id':'c1','relation':'supports'}])
    def test_bad_financial_digest(self):
        fin=deepcopy(self.fin);fin['inputs']['price']=2
        with self.assertRaisesRegex(ValueError,'fingerprint'): reconcile_assumptions(fin,self.market,[])
    def test_bad_market_digest(self):
        market=deepcopy(self.market);market['evidence'][0]['claim']='altered'
        with self.assertRaisesRegex(ValueError,'fingerprint'): reconcile_assumptions(self.fin,market,[])
    def test_stale(self):
        r=reconcile_assumptions(self.fin,self.market,[{'assumption':'price','evidence_id':'p1','relation':'supports'}],as_of='2028-11-19')
        self.assertTrue(r['findings'][0]['stale'])
    def test_duplicate_link(self):
        l={'assumption':'price','evidence_id':'p1','relation':'supports'}
        with self.assertRaises(ValueError): reconcile_assumptions(self.fin,self.market,[l,l])
    def test_export(self):
        import json
        r=reconcile_assumptions(self.fin,self.market,[])
        self.assertEqual(json.loads(export_reconciliation_json(r))['assessment_sha256'],r['assessment_sha256'])
    def test_reproducible(self):
        a=reconcile_assumptions(self.fin,self.market,[],as_of='2026-11-19')
        b=reconcile_assumptions(self.fin,self.market,[],as_of='2026-11-19')
        self.assertEqual(a['assessment_sha256'],b['assessment_sha256'])

if __name__ == '__main__': unittest.main()
