import unittest
from dataclasses import replace
from gags_vic_market_intelligence import MarketEvidence, assess_market_evidence, export_market_json

BASE = MarketEvidence('e1','demand','customer_interview','Customer reports unmet need','interview-001','2026-11-01','primary',1)

class TestMarketIntelligence(unittest.TestCase):
    def test_empty(self):
        r=assess_market_evidence('Test',[])
        self.assertEqual(len(r['missing_dimensions']),5)
        self.assertIn('EVIDENCE GAP',r['market_gate'])
    def test_deterministic(self):
        a=replace(BASE,evidence_id='a'); b=replace(BASE,evidence_id='b',source='interview-002')
        self.assertEqual(assess_market_evidence('Test',[a,b])['evidence_sha256'],assess_market_evidence('Test',[b,a])['evidence_sha256'])
    def test_duplicate_id(self):
        with self.assertRaises(ValueError): assess_market_evidence('Test',[BASE,BASE])
    def test_invalid_date(self):
        with self.assertRaises(ValueError): assess_market_evidence('Test',[replace(BASE,observed_on='yesterday')])
    def test_invalid_strength(self):
        with self.assertRaises(ValueError): assess_market_evidence('Test',[replace(BASE,strength='guaranteed')])
    def test_invalid_value(self):
        with self.assertRaises(ValueError): assess_market_evidence('Test',[replace(BASE,supporting_value=float('nan'))])
    def test_primary_without_sales(self):
        ds=['demand','price','competition','cost','distribution']
        records=[replace(BASE,evidence_id=f'e{i}',dimension=d,source=f's{i}') for i,d in enumerate(ds)]
        r=assess_market_evidence('Test',records)
        self.assertIn('DEMAND VALIDATION',r['market_gate'])
    def test_transactional_sales(self):
        ds=['demand','price','competition','cost','distribution']
        records=[replace(BASE,evidence_id=f'e{i}',dimension=d,source=f's{i}') for i,d in enumerate(ds)]
        records[0]=replace(records[0],kind='paid_order',strength='transactional')
        self.assertIn('HUMAN REVIEW',assess_market_evidence('Test',records)['market_gate'])
    def test_financial_link(self):
        f={'schema_version':'gags-vic-1.0','product':'Test','inputs_sha256':'abc'}
        r=assess_market_evidence('Test',[BASE],f)
        self.assertEqual(r['linked_financial_inputs_sha256'],'abc')
        with self.assertRaises(ValueError): assess_market_evidence('Other',[BASE],f)
    def test_json_export(self):
        import json
        r=assess_market_evidence('Test',[BASE])
        self.assertEqual(json.loads(export_market_json(r))['evidence_sha256'],r['evidence_sha256'])

if __name__=='__main__': unittest.main()
