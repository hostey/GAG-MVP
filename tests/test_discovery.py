import unittest
from gags_assurance import discovery,kernel

class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.g=kernel.genome('Process waste','Mechanical processor',['physical'],['physical_harm'],'Power','Workers',[dict(text='Throughput',method='mean',unit='kg/h',direction='minimum',target=10)])
        self.r={'0':[kernel.evaluate(self.g['claims'][0],b'value\n1\n2\n3\n')]}
        self.links=[dict(source='claim:0',target='operations',reason='Throughput constrains capacity'),dict(source='operations',target='commercial',reason='Capacity constrains revenue')]
    def test_transitive(self):
        r=discovery.analyse(self.g,self.r,self.links)
        self.assertEqual(r['claim_status']['claim:0'],'contradicted'); self.assertEqual(len(r['impacts']),2); self.assertFalse(r['deployment_authorized'])
    def test_missing(self):
        self.assertEqual(discovery.analyse(self.g,{},self.links)['impacts'][0]['origin_status'],'missing_evidence')
    def test_conflict(self):
        self.r['0'].append(kernel.evaluate(self.g['claims'][0],b'value\n20\n21\n22\n'))
        self.assertEqual(discovery.analyse(self.g,self.r,self.links)['claim_status']['claim:0'],'conflicting')
    def test_cycle(self):
        self.links.append(dict(source='commercial',target='claim:0',reason='Feedback'))
        self.assertEqual(len(discovery.analyse(self.g,self.r,self.links)['impacts']),2)
    def test_invalid(self):
        with self.assertRaises(ValueError): discovery.analyse(self.g,self.r,[dict(source='claim:0',target='unknown',reason='x')])
    def test_no_false_clearance(self):
        r=discovery.analyse(self.g,{'0':[kernel.evaluate(self.g['claims'][0],b'value\n20\n21\n22\n')]},self.links)
        self.assertEqual(r['impacts'],[]); self.assertTrue(r['critical_open']); self.assertFalse(r['deployment_authorized'])
