import unittest
from gags_assurance.adaptive import compile_plan
class TestPlan(unittest.TestCase):
 def test_routes(self):
  for m in ['physical','software','ai','research','service','material','unknown']:
   p=compile_plan('Example',['Claim'],[m],[]); ids={n['id'] for n in p['nodes']}; self.assertIn('method:'+m,ids); self.assertEqual('method:ai' in ids,m=='ai'); self.assertFalse(p['deployment_authorized']); self.assertTrue(all(set(n['depends_on'])<=ids for n in p['nodes']))
 def test_hybrid(self):
  p=compile_plan('Hybrid',['Claim'],['physical','ai'],['health']); self.assertTrue(any(n['id']=='risk:health' and n['critical'] for n in p['nodes']))
 def test_invalid(self):
  with self.assertRaises(ValueError): compile_plan('Example',['Claim'],['fake'],[])
