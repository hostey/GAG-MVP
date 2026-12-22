import unittest
from dataclasses import replace
from gags_vic_competitive_intelligence import CompetitorEvidence, analyze_competitors, discover_competitor_leads

class TestCompetitiveIntelligence(unittest.TestCase):
    def setUp(self):
        self.a=CompetitorEvidence('C1','Alpha','direct','Farm alerts','https://example.org/a','2026-09-10','Monthly subscription',
            'independently_checked',12000,'NGN','per month','farms','Nigeria')
        self.b=CompetitorEvidence('C2','Beta','substitute','SMS advisory','https://example.org/b','2026-09-11','SMS advice',
            'source_observed',5000,'NGN','per month','farms','Nigeria')
    def test_coverage(self):
        r=analyze_competitors('Product',[self.a,self.b],as_of='2026-11-19',target_currency='NGN',target_price_unit='per month')
        self.assertEqual(r['coverage']['competitors'],2)
        self.assertEqual(r['coverage']['independently_checked_comparable_prices'],1)
    def test_reproducible(self):
        a=analyze_competitors('P',[self.a,self.b],as_of='2026-11-19')
        b=analyze_competitors('P',[self.b,self.a],as_of='2026-11-19')
        self.assertEqual(a['assessment_sha256'],b['assessment_sha256'])
    def test_duplicate(self):
        with self.assertRaises(ValueError): analyze_competitors('P',[self.a,self.a])
    def test_bad_url(self):
        with self.assertRaises(ValueError): analyze_competitors('P',[replace(self.a,source_url='file:///etc/passwd')])
    def test_price_requires_units(self):
        with self.assertRaises(ValueError): analyze_competitors('P',[replace(self.a,price_unit='')])
    def test_no_false_verification(self):
        r=analyze_competitors('P',[replace(self.a,status='unverified'),self.b],as_of='2026-11-19',target_currency='NGN',target_price_unit='per month')
        self.assertIn('RESEARCH REQUIRED',r['decision_gate'])
    def test_currency_not_converted(self):
        r=analyze_competitors('P',[self.a,replace(self.b,currency='USD')],as_of='2026-11-19',target_currency='NGN',target_price_unit='per month')
        self.assertEqual(len(r['price_comparisons']),1)
    def test_no_key(self):
        with self.assertRaises(ValueError): discover_competitor_leads('farm advisory',api_key='')
    def test_stale(self):
        r=analyze_competitors('P',[replace(self.a,observed_on='2020-01-01')],as_of='2026-11-19')
        self.assertIn('Source older than 365 days',r['records'][0]['warnings'])

if __name__=='__main__': unittest.main()
