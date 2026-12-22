"""Run offline by the system operator, never expose as a Streamlit page."""
import argparse
from gags_vic.workflow.evidence_access import provision
p=argparse.ArgumentParser()
p.add_argument('--db',required=True)
p.add_argument('--venture',required=True)
p.add_argument('--sub',required=True,help='Immutable OIDC subject claim')
p.add_argument('--name',required=True)
p.add_argument('--role',required=True,choices=('submitter','reviewer','admin'))
a=p.parse_args()
provision(a.db,a.venture,a.sub,a.name,a.role)
print('Role provisioned for venture:',a.venture)
