import unittest,tempfile,sqlite3
from pathlib import Path
from gags_assurance.kernel import genome,evaluate,graph,save,history
from gags_orchestrator.gateway import init
class KernelTests(unittest.TestCase):
 def setUp(self):
  self.c=dict(text='Throughput',method='mean',direction='minimum',target=10,unit='kg/h')
  self.g=genome('Recover waste','Mechanical separation',['physical'],['physical_harm'],'Power','Workers',[self.c])
 def test_mean(self):
  self.assertEqual(evaluate(self.c,b'value\n12\n13\n14\n')['status'],'supports')
 def test_conflict(self):
  a=evaluate(self.c,b'value\n12\n13\n14\n'); b=evaluate(self.c,b'value\n1\n2\n3\n'); self.assertTrue(any(n['type']=='contradiction' for n in graph(self.g,{'0':[a,b]})['nodes']))
 def test_binary(self):
  c=dict(self.c,method='proportion',target=.9,unit='fraction'); self.assertEqual(evaluate(c,b'value\n'+b'1\n'*100)['status'],'supports')
 def test_invalid(self):
  with self.assertRaises(ValueError): evaluate(self.c,b'value\nNaN\n2\n')
 def test_unknown(self):
  g=genome('Outcome','Unknown invention',[],[],'Unknown','Unknown',[self.c]); self.assertIn('unknown',g['plan']['mechanisms'])
 def test_storage(self):
  with tempfile.TemporaryDirectory() as d:
   db=Path(d)/'test.db'
   with sqlite3.connect(db) as c:
    c.execute('CREATE TABLE projects(id TEXT PRIMARY KEY,status TEXT,project_type TEXT)'); c.execute("INSERT INTO projects VALUES('p','active','venture')")
   init(db)
   with sqlite3.connect(db) as c: c.execute("INSERT INTO gateway_versions VALUES('v','p','1','{}','now')")
   save(db,'p','v',self.g,{}); self.assertEqual(len(history(db,'p','v')),1)
   with self.assertRaises(ValueError): save(db,'p','wrong',self.g,{})
   with sqlite3.connect(db) as c: c.execute("UPDATE scientific_kernel_runs SET payload='{}'")
   self.assertIsNone(history(db,'p','v')[0]['payload'])
if __name__=='__main__': unittest.main()
