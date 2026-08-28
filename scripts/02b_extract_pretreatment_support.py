"""Extract treatment-indication/severity support strictly before beta-blocker start.

Binary flags use the -6 h to +6 h admission window, truncated strictly before
the first recorded principal-set beta-blocker initiation.  Only aggregates print.
"""
from __future__ import annotations
import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
import duckdb,numpy as np,pandas as pd

ROOT=Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2");CACHE=ROOT/"cache";RESULTS=ROOT/"results"
DATA=Path(r"E:\TBI subtype\data")
VASO=(221906,221749,229632,229631,229630,221289,229617,222315,221662)
SED=(222168,221668,225150,229420,221744,225942,225972)

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()

def prep_base(db):
 p=CACHE/f"{db}_analysis.parquet";d=pd.read_parquet(p);d.id=d.id.astype(str)
 # Support window: -6 h to +6 h around ICU admission, truncated strictly
 # before first principal-set initiation (init_h), per docstring intent.
 # Hard-coding 0.0 (bug, fixed 2026-08-04) made the flags cover only the
 # pre-admission 6 h, which is empty for MIMIC chartevents/inputevents.
 d['support_upper_h']=pd.to_numeric(d['init_h'],errors='coerce').fillna(6.0).clip(upper=6.0,lower=0.0)
 return d,p

def finish(db,d,p,flags):
 flags.to_parquet(CACHE/f"{db}_support_flags.parquet",index=False)
 replace=[c for c in flags.columns if c!='id']
 d=d.drop(columns=[c for c in replace if c in d],errors='ignore')
 d=d.merge(flags,on='id',how='left')
 cols=['baseline_mechvent','baseline_vasopressor','baseline_sedative','baseline_icp_monitor']
 for c in cols:d[c]=d[c].fillna(0).astype(int)
 for c in [x for x in replace if x not in cols]:d[c]=d[c].fillna(0).astype(int)
 chronic=[c for c in ['htn','afib','ihd','chf','diabetes','renal','chronic_pulm','cancer','dementia'] if c in d]
 if chronic:d['comorbidity_count']=d[chronic].sum(axis=1).astype(int)
 d=d.drop(columns=['support_upper_h'],errors='ignore');d.to_parquet(p,index=False)
 elig=d[d.prevalent.eq(0)]
 return {"n_new_user":int(len(elig)),"prevalence":{c:float(elig[c].mean()) for c in cols},
         "analysis_path":str(p),"analysis_sha256":sha(p)}

def mimic4(con):
 d,p=prep_base('mimic4');key=CACHE/'_m4_support_key.parquet';d[['id','stay_id','intime','support_upper_h']].to_parquet(key,index=False)
 cached=CACHE/'mimic4_support_flags.parquet'
 if cached.exists() and '--force' not in sys.argv:return finish('mimic4',d,p,pd.read_parquet(cached))
 ie=(DATA/'mimic-iv-3.1/icu/inputevents.csv.gz').as_posix();ce=(DATA/'mimic-iv-3.1/icu/chartevents.csv.gz').as_posix();kp=key.as_posix()
 drug=con.execute(f"""SELECT k.id,
  max(CASE WHEN i.itemid IN {VASO} THEN 1 ELSE 0 END) baseline_vasopressor,
  max(CASE WHEN i.itemid IN {SED} THEN 1 ELSE 0 END) baseline_sedative
 FROM read_csv_auto('{ie}') i JOIN read_parquet('{kp}') k ON i.stay_id=k.stay_id
 WHERE i.starttime>=k.intime-INTERVAL 6 HOUR
   AND date_diff('second',k.intime,i.starttime)/3600.0<=k.support_upper_h
   AND coalesce(i.statusdescription,'')!='Rewritten'
 GROUP BY k.id""").df()
 resp=con.execute(f"""SELECT k.id,
  max(CASE WHEN c.itemid IN (223848,223849,229314) THEN 1 ELSE 0 END) baseline_mechvent,
  max(CASE WHEN c.itemid IN (226474,229518,229521,229539) THEN 1 ELSE 0 END) baseline_icp_monitor
 FROM read_csv_auto('{ce}',types={{'value':'VARCHAR'}},strict_mode=false,ignore_errors=true) c
 JOIN read_parquet('{kp}') k ON c.stay_id=k.stay_id
 WHERE c.itemid IN (223848,223849,229314,226474,229518,229521,229539)
   AND c.charttime>=k.intime-INTERVAL 6 HOUR
   AND date_diff('second',k.intime,c.charttime)/3600.0<=k.support_upper_h
 GROUP BY k.id""").df()
 flags=d[['id']].merge(drug,on='id',how='left').merge(resp,on='id',how='left')
 return finish('mimic4',d,p,flags)

def eicu(con):
 d,p=prep_base('eicu');key=CACHE/'_eicu_support_key.parquet';d[['id','patientunitstayid','support_upper_h']].to_parquet(key,index=False)
 cached=CACHE/'eicu_support_flags.parquet'
 if cached.exists() and '--force' not in sys.argv:return finish('eicu',d,p,pd.read_parquet(cached))
 kp=key.as_posix();inf=(DATA/'eicu-crd-2.0/infusionDrug.csv.gz').as_posix();resp=(DATA/'eicu-crd-2.0/respiratoryCharting.csv.gz').as_posix();np=(DATA/'eicu-crd-2.0/nurseCharting.csv.gz').as_posix()
 drug=con.execute(f"""SELECT k.id,
  max(CASE WHEN lower(i.drugname) LIKE '%norepinephrine%' OR lower(i.drugname) LIKE '%phenylephrine%'
                OR lower(i.drugname) LIKE '%vasopressin%' OR lower(i.drugname) LIKE '%dopamine%'
                OR lower(i.drugname) LIKE '%epinephrine%' THEN 1 ELSE 0 END) baseline_vasopressor,
  max(CASE WHEN lower(i.drugname) LIKE '%propofol%' OR lower(i.drugname) LIKE '%midazolam%'
                OR lower(i.drugname) LIKE '%dexmedetomidine%' OR lower(i.drugname) LIKE '%fentanyl%'
           THEN 1 ELSE 0 END) baseline_sedative
 FROM read_csv_auto('{inf}') i JOIN read_parquet('{kp}') k USING(patientunitstayid)
 WHERE i.infusionoffset>=-360 AND i.infusionoffset/60.0<=k.support_upper_h GROUP BY k.id""").df()
 vent=con.execute(f"""SELECT k.id,1 baseline_mechvent
 FROM read_csv_auto('{resp}',strict_mode=false,ignore_errors=true) r JOIN read_parquet('{kp}') k USING(patientunitstayid)
 WHERE r.respcharttypecat='respFlowPtVentData' AND r.respchartoffset>=-360
   AND r.respchartoffset/60.0<=k.support_upper_h GROUP BY k.id""").df()
 icp=con.execute(f"""SELECT k.id, max(1) baseline_icp_monitor
 FROM read_csv_auto('{np}') n JOIN read_parquet('{kp}') k USING(patientunitstayid)
 WHERE lower(n.nursingchartcelltypevallabel)='icp'
   AND n.nursingchartoffset>=-360 AND n.nursingchartoffset/60.0<=k.support_upper_h GROUP BY k.id""").df()
 # Comorbidities for eICU are taken as-is from 01 (whole-stay diagnosis table,
 # no offset window), matching MIMIC's whole-hospitalisation ICD extraction.
 # A windowed re-extraction here (diagnosisoffset<=support_upper_h) used to
 # overwrite the 01 values with a narrower definition, making eICU asymmetric
 # vs MIMIC. Removed 2026-08-05; the 01 columns now pass through untouched.
 flags=d[['id']].merge(drug,on='id',how='left').merge(vent,on='id',how='left').merge(icp,on='id',how='left')
 return finish('eicu',d,p,flags)

def mimic3(con):
 d,p=prep_base('mimic3');key=CACHE/'_m3_support_key.parquet';d[['id','ICUSTAY_ID','INTIME','support_upper_h']].to_parquet(key,index=False)
 cached=CACHE/'mimic3_support_flags.parquet'
 if cached.exists() and '--force' not in sys.argv:return finish('mimic3',d,p,pd.read_parquet(cached))
 kp=key.as_posix();mv=(DATA/'mimic-iii-1.4/INPUTEVENTS_MV.csv.gz').as_posix();cv=(DATA/'mimic-iii-1.4/INPUTEVENTS_CV.csv.gz').as_posix();di=(DATA/'mimic-iii-1.4/D_ITEMS.csv.gz').as_posix();ce=(DATA/'mimic-iii-1.4/CHARTEVENTS.csv.gz').as_posix()
 def qdrug(path,timecol):
  return con.execute(f"""SELECT k.id,
   max(CASE WHEN lower(x.LABEL) LIKE '%norepinephrine%' OR lower(x.LABEL) LIKE '%phenylephrine%'
                 OR lower(x.LABEL) LIKE '%vasopressin%' OR lower(x.LABEL) LIKE '%dopamine%'
                 OR lower(x.LABEL) LIKE '%epinephrine%' THEN 1 ELSE 0 END) baseline_vasopressor,
   max(CASE WHEN lower(x.LABEL) LIKE '%propofol%' OR lower(x.LABEL) LIKE '%midazolam%'
                 OR lower(x.LABEL) LIKE '%dexmedetomidine%' OR lower(x.LABEL) LIKE '%fentanyl%'
            THEN 1 ELSE 0 END) baseline_sedative
  FROM read_csv_auto('{path}',strict_mode=false,ignore_errors=true) i
  JOIN read_csv_auto('{di}') x ON i.ITEMID=x.ITEMID JOIN read_parquet('{kp}') k ON i.ICUSTAY_ID=k.ICUSTAY_ID
  WHERE {timecol}>=k.INTIME-INTERVAL 6 HOUR AND date_diff('second',k.INTIME,{timecol})/3600.0<=k.support_upper_h
    AND (lower(x.LABEL) LIKE '%norepinephrine%' OR lower(x.LABEL) LIKE '%phenylephrine%'
      OR lower(x.LABEL) LIKE '%vasopressin%' OR lower(x.LABEL) LIKE '%dopamine%' OR lower(x.LABEL) LIKE '%epinephrine%'
      OR lower(x.LABEL) LIKE '%propofol%' OR lower(x.LABEL) LIKE '%midazolam%'
      OR lower(x.LABEL) LIKE '%dexmedetomidine%' OR lower(x.LABEL) LIKE '%fentanyl%') GROUP BY k.id""").df()
 a=qdrug(mv,'i.STARTTIME');b=qdrug(cv,'i.CHARTTIME');drug=pd.concat([a,b]).groupby('id',as_index=False).max()
 resp=con.execute(f"""SELECT k.id,
  max(CASE WHEN c.ITEMID IN (720,223849) THEN 1 ELSE 0 END) baseline_mechvent,
  max(CASE WHEN c.ITEMID IN (226,1374,2045,2635,2660,2733,2745,2870,2956,2985,3000,5856,7116,8218,8298,8299,8305) THEN 1 ELSE 0 END) baseline_icp_monitor
 FROM read_csv_auto('{ce}',types={{'VALUE':'VARCHAR'}},strict_mode=false,ignore_errors=true) c
 JOIN read_parquet('{kp}') k ON c.ICUSTAY_ID=k.ICUSTAY_ID
 WHERE c.ITEMID IN (720,223849,226,1374,2045,2635,2660,2733,2745,2870,2956,2985,3000,5856,7116,8218,8298,8299,8305) AND c.CHARTTIME>=k.INTIME-INTERVAL 6 HOUR
   AND date_diff('second',k.INTIME,c.CHARTTIME)/3600.0<=k.support_upper_h GROUP BY k.id""").df()
 flags=d[['id']].merge(drug,on='id',how='left').merge(resp,on='id',how='left')
 return finish('mimic3',d,p,flags)

def main():
 if '--snapshot-current' in sys.argv:
  cols=['id','baseline_mechvent','baseline_vasopressor','baseline_sedative','baseline_icp_monitor']
  for db in ['mimic4','eicu','mimic3']:
   d=pd.read_parquet(CACHE/f'{db}_analysis.parquet');d[cols].to_parquet(CACHE/f'{db}_support_flags.parquet',index=False)
   print('SNAPSHOT='+db)
  return
 con=duckdb.connect();con.execute('PRAGMA threads=4');out={}
 selected=None
 if '--db' in sys.argv:
  i=sys.argv.index('--db');selected=sys.argv[i+1]
 builders=[('mimic4',mimic4),('eicu',eicu),('mimic3',mimic3)]
 for name,fn in builders:
  if selected and name!=selected:continue
  print('START='+name,flush=True);out[name]=fn(con);print('DONE='+name+' '+json.dumps(out[name]['prevalence']),flush=True)
 p=RESULTS/'02b_pretreatment_support_manifest.json';p.write_text(json.dumps({"version":"ccw48_v2.1_pretreatment_support","generated_utc":datetime.now(timezone.utc).isoformat(),"script_sha256":sha(Path(__file__)),"databases":out},indent=2),encoding='utf-8');print('MANIFEST='+str(p))
if __name__=='__main__':main()
