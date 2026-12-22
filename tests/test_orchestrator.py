from test_gateway import TestGateway
from gags_orchestrator.execution_engine import execute
from gags_orchestrator.gateway import history,run,register
import pandas as pd
class TestSprint2(TestGateway):
    def test_legacy(self):
        run(self.db,self.p,self.v); execute(self.db,self.p,self.v); self.assertEqual([x['report']['schema'] for x in history(self.db,self.p,self.v)],[2,1])
    def test_small_sample(self):
        execute(self.db,self.p,self.v,pd.DataFrame({'y':[0,1,0,1],'p':[0,1,1,0],'g':['a','a','b','b']}),'y','p','g',binary_confirmed=True); r=history(self.db,self.p,self.v)[0]['report']; self.assertEqual(r['tasks']['uncertainty'],'insufficient_support'); self.assertFalse(r['governed_reliance'])
    def test_failure_isolation(self):
        from gags_platform.workspace import save_report
        save_report(self.db,self.p,'financial',{'revenue':100}); execute(self.db,self.p,self.v,pd.DataFrame({'y':[3],'p':[1]}),'y','p',binary_confirmed=True); r=history(self.db,self.p,self.v)[0]['report']; self.assertEqual(r['tasks']['binary_classifier'],'failed'); self.assertEqual(r['tasks']['commercial_retrieval'],'retrieved_unreviewed')
    def test_confirmation(self):
        self.assertRaises(ValueError,execute,self.db,self.p,self.v,pd.DataFrame({'y':[0],'p':[0]}),'y','p')
    def test_bootstrap(self):
        f=pd.DataFrame({'y':[0,1]*40,'p':[0,1]*40,'g':['a']*40+['b']*40}); execute(self.db,self.p,self.v,f,'y','p','g',binary_confirmed=True); r=history(self.db,self.p,self.v)[0]['report']; self.assertEqual(r['tasks']['uncertainty'],'computed_unreviewed')
