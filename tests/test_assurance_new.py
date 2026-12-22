import unittest,tempfile
from pathlib import Path
import pandas as pd
from gags_assurance.engine import assess,save,history
from gags_platform.workspace import init_db,create_project
from gags_orchestrator.gateway import init,register
class TestAssurance(unittest.TestCase):
    def test_metrics(self):
        f=pd.DataFrame({'y':[1,1,0,0],'p':[1,0,0,1],'g':['a','b','a','b']}); r=assess(f,'y','p','g',access={'a':.1,'b':.3}); self.assertEqual(r['model']['accuracy'],.5); self.assertEqual(r['fairness']['fnr_gap'],1); self.assertFalse(r['deployment_authorized']); self.assertEqual(r['recommendation'],'Redesign')
    def test_invalid(self):
        with self.assertRaises(ValueError): assess(pd.DataFrame({'y':[2],'p':[0],'g':['a']}),'y','p','g')
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'x.db'; init_db(db); init(db); p=create_project(db,'Demo'); v=register(db,p,'1','AI software','test'); save(db,p,v,{'test':1},b'csv'); self.assertEqual(history(db,p,v)[0]['payload']['report'],{'test':1})
