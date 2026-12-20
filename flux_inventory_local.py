from pathlib import Path as P
import hashlib,json,zipfile,re,subprocess,csv,datetime as dt
import numpy as np,pyarrow as pa,pyarrow.parquet as pq,pyarrow.compute as pc
tracked=set(subprocess.check_output(['git','ls-files'],text=True).splitlines())
files=[];seen={}
if P('FLUX_DATASET_MANIFEST.json').exists():
 raise SystemExit('Existing recovery snapshot preserved. Use flux_transfer.py --scope inventory for verification.')
def stat(d,a,step):
 if not len(a):return
 diff=np.diff(a,prepend=d.get('last',a[0]))
 for k,v in [('duplicates',diff==0),('reverse',diff<0),('long_steps',diff>step),('off_step',diff%step!=0)]:
  d[k]=d.get(k,0)+int(v.sum())-int(k=='duplicates' and 'last' not in d)
 d.update(last=int(a[-1]),min=min(d.get('min',int(a.min())),int(a.min())),max=max(d.get('max',int(a.max())),int(a.max())))
def finish(d):
 if 'last' in d:
  d.pop('last')
  for k in ('min','max'):d[k]=str(np.datetime64(d[k],'ms' if d['timeframe']=='tick' else 's'))
def audit(p,d):
 tf=d['timeframe'];step={'M1':60,'M5':300,'M15':900,'M30':1800,'H1':3600,'H4':14400,'D1':86400}.get(tf,60)
 if p.suffix=='.parquet':
  q=pq.ParquetFile(p);s=q.schema_arrow
  d.update(rows=q.metadata.num_rows,columns=len(s),schema={f.name:str(f.type) for f in s},missing=dict.fromkeys(s.names,0),decoded_bytes=0)
  key=next((n for n in ['timestamp_utc','datetime','timestamp','time'] if n in s.names),None)
  if not key:d['warning']='unknown time schema'
  for b in q.iter_batches(batch_size=32768 if key else 512,use_threads=False):
   d['decoded_bytes']+=b.nbytes
   for n,c in zip(s.names,b.columns):
    d['missing'][n]+=c.null_count+(pc.sum(pc.is_nan(c)).as_py() or 0 if str(c.type) in ('double','float') else 0)
   if key:
    col=b.column(key).drop_null()
    if 'time_msc' in s.names:
     d['timeframe']='tick';step=1
     a=b.column('time_msc').to_numpy(zero_copy_only=False)
    elif str(col.type)=='string':
     a=pc.cast(col,pa.timestamp('us',tz='UTC')).to_numpy(zero_copy_only=False)
    else:a=col.to_numpy(zero_copy_only=False)
    if a.dtype.kind=='M':a=a.astype('datetime64[s]').astype('int64')
    else:a=a.astype('int64')
    stat(d,a,step)
  finish(d)
 elif p.suffix=='.zip':
  z=zipfile.ZipFile(p);d['members']={};d['decoded_bytes']=sum(i.file_size for i in z.infolist())
  for i in z.infolist():
   with z.open(i) as f:d['members'][i.filename]=hashlib.file_digest(f,'sha256').hexdigest()
   if not i.filename.lower().endswith('.csv'):continue
   hist='HISTDATA' in str(p)
   names=('time open high low close volume' if hist else 'open_time open high low close volume close_time quote_volume trades taker_base taker_quote ignore').split()
   d.update(schema={n:'text datetime' if hist and n=='time' else 'numeric text' for n in names},columns=len(names),rows=0,missing=dict.fromkeys(names,0),bad_width=0)
   day=None;a=[]
   with z.open(i) as f:
    for l in f:
     r=l.strip().split(b';' if hist else b',');d['rows']+=1
     if len(r)!=len(names):d['bad_width']+=1;continue
     if b'' in r:
      for n,v in zip(names,r):d['missing'][n]+=int(not v)
     t=r[0]
     if hist:
      if day!=t[:8]:day=t[:8];base=(dt.datetime.strptime(day.decode(),'%Y%m%d')-dt.datetime(1970,1,1)).days*86400
      a.append(base+3600*int(t[9:11])+60*int(t[11:13])+int(t[13:15]))
     else:a.append(int(t)//(1000000 if len(t)>14 else 1000))
     if len(a)>=32768:stat(d,np.array(a),step);a=[]
   stat(d,np.array(a),step);finish(d)
 elif p.suffix=='.csv':
  with p.open(encoding='utf-8-sig') as f:
   r=csv.reader(f);h=next(r);d.update(columns=len(h),schema=dict.fromkeys(h,'text'),rows=0,missing=dict.fromkeys(h,0))
   for row in r:
    d['rows']+=1
    for n,v in zip(h,row):d['missing'][n]+=int(not v)
for p in sorted([p for root in ['data','research','app','models','config'] for p in P(root).rglob('*') if p.is_file() and p.suffix not in ['.py','.pyc']] +list(P('.').glob('*.csv')),key=lambda p:p.suffix):
 path=p.as_posix();u=p.name.upper()
 sym=re.search('(?:[A-Z]{3}USD[T]?|USD[A-Z]{3})',u);tf=re.search('(?:_|-)(M15|M30|M1|M5|H1|H4|D1|1H)',u)
 with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 d=dict(path=path,absolute=str(p.resolve()),format=p.suffix[1:],bytes=p.stat().st_size,sha256=sha,backup='tracked at baseline' if path in tracked else 'local only',instrument=sym and sym[0],timeframe=('H1' if tf and tf[1]=='1H' else tf[1] if tf else 'M1' if 'FX_DATA' in path else None),source='Deriv inferred' if path.startswith('data/v2') else 'HistData inferred' if 'FX_DATA' in path else 'Binance inferred' if 'USDT' in u else 'project / unspecified',status='present; coverage unverified')
 if sha in seen:d['identical_to']=seen[sha]
 seen[sha]=path
 try:audit(p,d)
 except Exception as e:d['error']=type(e).__name__;print(path,str(e)[:80],flush=True)
 files.append(d)
 if len(files)%100==0:print(len(files),flush=True)
market=[d for d in files if d['path'].startswith('data/') and d['format'] in ('parquet','zip','csv')]
summary=dict(count=len(market),stored=sum(d['bytes'] for d in market),decoded=sum(d.get('decoded_bytes',0) for d in market))
print(summary)
P('FLUX_DATASET_MANIFEST.json').write_text(json.dumps(dict(market=summary,method='Market totals cover data/ parquet zip csv only. Arrow batch bytes plus ZIP expanded bytes. Duplicates are adjacent equal time keys, steps in seconds, naive dates retain source clock. Missing fields absent when not tested. Auxiliary assets hash only except CSV. No redistribution clearance.',files=files),indent=1))
