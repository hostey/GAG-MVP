import tempfile, unittest
from pathlib import Path
import pandas as pd
from gags_platform.workspace import init_db, create_project, save_report, set_project_status, connect
from gags_orchestrator.gateway import *
class TestGateway(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.db=Path(self.tmp.name)/'db.sqlite'; init_db(self.db); init(self.db); self.p=create_project(self.db,'Test'); self.v=register(self.db,self.p,'1','AI software','Test claims')
    def test_science(self):
        run(self.db,self.p,self.v,pd.DataFrame({'y':[0,1],'p':[0,1]}),'y','p'); r=history(self.db,self.p,self.v)[0]['report']; self.assertEqual(r['scientific']['overall']['n'],2); self.assertFalse(r['governed_reliance'])
    def test_commercial(self):
        save_report(self.db,self.p,'financial',{'revenue':100}); run(self.db,self.p,self.v); self.assertEqual(history(self.db,self.p,self.v)[0]['report']['commercial_reports'][0]['status'],'version_unlinked_unreviewed')
    def test_isolation(self):
        other=create_project(self.db,'Other'); self.assertRaises(ValueError,run,self.db,other,self.v); self.assertEqual(history(self.db,other,self.v),[])
    def test_archive(self):
        set_project_status(self.db,self.p,'archived'); self.assertRaises(ValueError,run,self.db,self.p,self.v)
    def test_tamper(self):
        run(self.db,self.p,self.v)
        with connect(self.db) as c: c.execute("UPDATE gateway_runs SET payload='{}'")
        self.assertIsNone(history(self.db,self.p,self.v)[0]['report'])
    def test_hardware(self):
        v=register(self.db,self.p,'2','Hardware / IoT','sensor'); run(self.db,self.p,v); self.assertEqual(history(self.db,self.p,v)[0]['report']['tasks']['hardware'],'physical_test_required')
