"""Python 3.10+. Offline integrity check. Does not extract or execute packaged code."""
import csv, hashlib, io, json, sys, zipfile
from collections import Counter
from pathlib import Path,PurePosixPath
here=Path(__file__).resolve().parent
base=here.parents[1]
gold='05_outputs/icg-v7-benchmark-20261214/icg_dev_54.json'
blind='05_outputs/dev54_blind_20261220_v1/'
adj='03_reports/2026-12-20_dev54_adjudication/'
sens='03_reports/2026-12-20_dev54_sensitivity/data/'
def check(v,why):
 if not v:raise ValueError(why)
def sha(data):return hashlib.sha256(data).hexdigest()
def entries(data):
 m={}
 for line in data.decode('utf-8-sig').splitlines():
  h,name=line.split('  ',1)
  check(len(h)==64 and name not in m and '..' not in PurePosixPath(name).parts and not name.startswith('/') and ':' not in name and chr(92) not in name and 'locked' not in name.lower(),name)
  m[name]=h
 return m
def table(data):return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
def verify(folder,workspace=False):
 ext=entries((folder/'SHA256SUMS').read_bytes())
 for f,h in ext.items():check(sha((folder/f).read_bytes())==h,f)
 with zipfile.ZipFile(folder/'dev54-review-v1.0.zip') as z:
  get=z.read
  m=entries(get('MANIFEST.sha256'))
  check(len(z.namelist())==len(m)+1 and set(z.namelist())==set(m)|{'MANIFEST.sha256'},'file list')
  for n,h in m.items():
   check(sha(get(n))==h,n)
   if n.startswith('release/'):check((folder/n[8:]).read_bytes()==get(n),n)
   if workspace and not n.startswith(('release/','blind_packet/')):
    check(sha((base/n).read_bytes())==h,n)
  for pre,path,n in [(blind,blind+'sealed.sha256',7),('blind_packet/',blind+'inputs.sha256',160),('',sens+'inputs.sha256',68)]:
   hashes=entries(get(path));check(len(hashes)==n,path)
   for f,h in hashes.items():
    if pre or f in m:check(m.get(pre+f)==h,f)
    elif workspace:
     check(f.startswith(('05_outputs/exp6_units/live_','05_outputs/exp_plan_v8/live_')),f)
     check(sha((base/f).read_bytes())==h,f)
  d=json.loads(get(gold))['records']
  q={v['question_id']:v for v in d}
  check(len(q)==len(d)==54,'Dev-54')
  idx=table(get('release/review_index.csv'))
  check(len(idx)==54 and {x['question_id'] for x in idx}==q.keys(),'question index')
  check(Counter(x['status'] for x in idx)=={'보류':10,'수정 제안':9,'유지':16,'재심 미대상':19},'groups')
  for i,x in enumerate(idx,1):
   g=q[x['question_id']]
   check(g['cohort']=='dev_54' and str(g['pmid'])==x['pmid'] and str(i)==x['seq'],x)
   check(m[f'blind_packet/{i:02}/full.xml']==g['xml_sha256'],i)
   check(int(x['dev44'])==int(x['status']!='보류') and int(x['dev35'])==int(x['status'] in ('유지','재심 미대상')),i)
  slots={v['value_id'] for g in d for a in g['gold_arms'].values() for v in a['value_records']}
  ev=table(get('05_outputs/dev54_evidence_v0_1/data/fields.csv'))
  check(len(slots)==len(ev)==306 and slots=={v['value_id'] for v in ev},'slots')
  cf=table(get(adj+'fields.csv'))
  check(Counter(v['재심'] for v in cf)=={'유지':66,'보류':43,'수정 제안':19},'fields')
  check(len(table(get('release/change_candidates.csv')))==9 and len(table(get('release/pending_fields.csv')))==43,'review')
  check(len(table(get(sens+'metrics.csv')))==129,'sensitivity')
  print('PASS',len(m),'files, 54 questions, 306 slots, 128 reviewed fields. Workspace:',workspace)
if __name__=='__main__':verify(here,'--workspace' in sys.argv)
