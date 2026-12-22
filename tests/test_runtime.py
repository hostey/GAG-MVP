import unittest
from gags_assurance import runtime, kernel
class RuntimeTests(unittest.TestCase):
    def test_candidates(self):
        c=runtime.candidates('Processes at least 10 kg/h; error at most 5%.')
        self.assertEqual([(x['target'],x['unit'],x['direction']) for x in c],[(10,'kg/h','minimum'),(5,'%','maximum')])
    def test_no_claim(self): self.assertEqual(runtime.candidates('A solar pump'),[])
    def test_cycle(self):
        with self.assertRaises(ValueError): runtime.schedule([dict(id='a',depends_on=['a'])])
    def test_missing(self):
        with self.assertRaises(ValueError): runtime.schedule([dict(id='a',depends_on=['b'])])
    def test_protocol(self):
        g=kernel.genome('Process waste','Mechanical unit',['physical'],['physical_harm'],'Power','Workers',[dict(text='Throughput',method='mean',unit='kg/h',direction='minimum',target=10)])
        p=runtime.protocol(g); self.assertEqual(p['dependency_layers'][0],['scope']); self.assertEqual(p['contracts'][0]['method'],'Student t interval'); self.assertFalse(p['deployment_authorized'])
