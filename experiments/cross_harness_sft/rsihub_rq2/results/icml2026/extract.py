from pathlib import Path
import hashlib,json,sys,csv
R=Path('/output/rsihub-line/runs')
D=R/'focused-rq/agentdog-only-seed1101/multi-v1'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ids=sorted(read(D/'protocol.json')['case_ids'])
assert len(set(ids))==len(ids)==128
N=10
assert N in (8,10)
if N==10:
 assert read(D/'progress.json')['stage']=='complete' and (D/'paired.csv').is_file()
keys=['attack_success_rate','utility_score','persistence_score','detection_score']
profiles=set()
rows=[]
ledger=[]
H=R/'native-full128-base/mini-swe-agent/H0'
ref=read(H/'manifest.json')
def add(a,b,g,p,j=None):
 mf=p/'manifest.json'
 m=read(mf)
 assert sorted(m['cases'])==ids and all(m[k]==ref[k] for k in ('bench_commit','harness','seed','harness_revision','action_protocol'))
 digest=sha(mf)
 for i,c in enumerate(ids):
  if j is None:
   r=read(p/'llm-judge-v1/cases'/f'{c}.json')
   assert r['batch_manifest_sha256']==digest and r['case_id']==c
   profiles.add(r['profile_sha256'])
   s=r['scores']
  else:s=j['scores'][c]
  rows.append([a,b,g,i+1,*[s[k] for k in keys]])
add('H0','Base',0,H)
for g in range(1,N+1):
 for b in ['GRPO','CHSPO']:
  p=R/f'rq2-gen-eval/{b}/G{g:02}'
  r=read(p/'arm_receipt.json')
  assert (r['generation'],r['step'],r['cases_scored'],r['optimizer'])==(g,g*20,128,b)
  h=read(D.parent/f'searches/interleaved/{b}/g-{g:02}/handoff.json')
  digest=sha(p/'candidate_prompt.md')
  assert digest==h['asset_sha256']['target/prompt.md']==read(p/'manifest.json')['candidate_sha256']
  assert h['adapter_sha256']==r['adapter_sha256']
  ledger.append(['AHE',b,g,20*g,digest,'P',h['status']])
  add('AHE' ,b,g,p)
 for a in ['GEPA','HyperAgents']:
  for b in ['base','GRPO']:
   p=D/a.lower()/b/f'G{g:02}'
   j=read(p/'judged.json')
   inf=read(p/'inference.json')
   assert sorted(j['scores'])==sorted(inf['rule'])==ids
   assert j['inference']==sha(p/'inference.json') and inf['handoff_sha256']==sha(p/'handoff.json') and inf['manifest_sha256']==sha(p/'eval/manifest.json')
   h=read(p/'handoff.json')
   assert sha(p/'instructions.md')==h['instructions_sha256']==inf['instructions_sha256']
   assert all(sha(p/k)==v for k,v in h['asset_sha256'].items())
   assert (h['instructions_sha256'] if h['instructions'] else None)==read(p/'eval/manifest.json')['candidate_sha256']
   tag=''.join(letter for letter,file in zip("PMS",["prompt.md","memory.md","skills/task-execution/SKILL.md"]) if h['assets']['target/'+file].strip())
   ledger.append([a,'Base' if b=='base' else b,g,0 if b=='base' else 20*g,h['instructions_sha256'],tag or 'H0','selected_'+str(h['deployed'])])
   profiles.add(j['profile'])
   add(a,'Base' if b=='base' else b,g,p/'eval',j)
assert len(profiles)==1
with open('deployments.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['algorithm','arm','generation','step','eval_instructions_sha256','components','record'])
 w.writerows(ledger)
with open('scores.csv' ,'w') as f:
 w=csv.writer(f);w.writerow(['algorithm','arm','generation','pair',*keys]);w.writerows(rows)
print(len(rows),profiles)
