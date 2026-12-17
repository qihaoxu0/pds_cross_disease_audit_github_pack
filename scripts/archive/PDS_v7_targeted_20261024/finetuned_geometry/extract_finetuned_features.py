"""Stage-locked retained-checkpoint inference; all writes stay in the new branch."""
from pathlib import Path
import argparse, csv, gc, hashlib, json, os, subprocess, sys, time, traceback
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false';os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0'
import numpy as np
import torch
from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer
import source_api_stress as s
HERE=s.HERE;ROOT=s.ROOT;FINE=s.FINE;MODEL=s.MODEL
CONDITIONS=['internal_group_split','holdout_cough_records','holdout_vertigo_records','holdout_wheeze_records']
VIEWS=['full','exam'];SEEDS=[20261024,20261025,20261026]
EXTERNAL=ROOT/'PDS_Q1_strengthening_20261023/external_admission/MTCMB_MSDD_admitted_cohort.jsonl'
LEDGER=None


def durable_ledger():
    if LEDGER is None:return
    path=HERE/'forward_ledgers'/f"{LEDGER['system']}__{LEDGER['phase']}.json"
    path.parent.mkdir(exist_ok=True);tmp=path.with_suffix('.json.tmp');s.write(tmp,LEDGER);tmp.replace(path)


def count_forward(role,device,rows):
    assert LEDGER is not None
    LEDGER['completed_encoder_forward_batches']+=1;LEDGER['completed_encoder_forward_record_processing_count']+=rows
    key='target' if role in ['target','MTCMB100'] else 'source'
    LEDGER[f'completed_{key}_encoder_forward_batches']+=1;LEDGER[f'completed_{key}_encoder_forward_record_processing_count']+=rows
    LEDGER['last_completed_role']=role;LEDGER['last_completed_device']=device
    durable_ledger()


def readcsv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def role_data(condition,role):
    if role=='MTCMB100':
        result=[json.loads(x) for x in EXTERNAL.read_text().splitlines() if x.strip()]
        for r in result:
            assert all(k in r for k in ['row_id','dependence_group','target','text','exam_text'])
            r['exam']=r['exam_text']
        assert len(result)==100 and len({r['row_id'] for r in result})==100
        return result
    rows={r['row_id']:r for r in s.load_data()}
    manifest=[r for r in readcsv(FINE/'partition_manifest.csv') if r['condition']==condition and r['split']==role]
    result=[rows[r['row_id']] for r in manifest]
    assert all(r['dependence_group']==m['dependence_group'] and r['target']==int(m['target']) for r,m in zip(result,manifest))
    return result


def sid(c,v,seed):return f'{c}__{v}__{seed}'
def runs():return [sid(c,v,seed) for c in CONDITIONS for v in VIEWS for seed in SEEDS]


def prepare():
    assert not (HERE/'EXTRACTION_PROTOCOL.json').exists()
    stress=s.read(HERE/'SOURCE_API_STRESS_RESULT.json');assert stress['status']=='PASS_SOURCE_ONLY_API_RUNTIME_STRESS'
    profile=s.read(HERE/'SOURCE_BATCH_PROFILE_RESULT.json');assert profile['status']=='PASS_SOURCE_ONLY_RUNTIME_BATCH_PROFILE'
    batch=profile['selected_runtime_batch_size']
    files=[HERE.parent/'ROUND_PROTOCOL.json',HERE/'PROTOCOL_PROPOSAL.json',HERE/'source_api_stress.py',HERE/'source_batch_profile.py',
           HERE/'SOURCE_API_STRESS_PLAN_LOCK.json',HERE/'SOURCE_API_STRESS_RESULT.json',HERE/'SOURCE_BATCH_PROFILE_PLAN_LOCK.json',HERE/'SOURCE_BATCH_PROFILE_RESULT.json',
           FINE/'partition_manifest.csv',FINE/'review/cpu_replay_manifest.json',FINE/'review/cpu_replay_lock.json',FINE/'protocol.json',
           ROOT/'PDS_text_research_20261021/cohort.jsonl',EXTERNAL,
           ROOT/'sources/training_search_20261021/downloaded_records/TCM_SD_test.json',ROOT/'sources/training_search_20261021/downloaded_records/TCM_SD_TCM_SD_train_dev.zip']
    files += [MODEL/f for f in ['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json']]
    for name in runs():files += [FINE/'fits'/name/f for f in ['best_model.pt','result.json','scores.csv','D_select_logits.npy']]
    manifest=[]
    for condition in CONDITIONS:
        group_sets=[]
        for role in ['source_train','D_select','D_gate','target']:
            rr=role_data(condition,role);groups={r['dependence_group'] for r in rr};group_sets.append(groups)
            manifest.append({'condition':condition,'role':role,'record_count':len(rr),'group_count':len(groups),
                             'ordered_row_ids':[r['row_id'] for r in rr],
                             'ordered_inventory_sha256':hashlib.sha256(json.dumps([(r['row_id'],r['dependence_group'],r['target']) for r in rr],ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
                             'full_text_sha256':hashlib.sha256(json.dumps([r['text'] for r in rr],ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
                             'exam_text_sha256':hashlib.sha256(json.dumps([r['exam'] for r in rr],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()})
        assert all(not group_sets[i]&group_sets[j] for i in range(4) for j in range(i+1,4))
    rr=role_data('internal_group_split','MTCMB100')
    manifest.append({'condition':'internal_group_split','role':'MTCMB100','record_count':len(rr),'group_count':len({r['dependence_group'] for r in rr}),
                     'ordered_row_ids':[r['row_id'] for r in rr],
                     'ordered_inventory_sha256':hashlib.sha256(json.dumps([(r['row_id'],r['dependence_group'],r['target']) for r in rr],ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
                     'full_text_sha256':hashlib.sha256(json.dumps([r['text'] for r in rr],ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
                     'exam_text_sha256':hashlib.sha256(json.dumps([r['exam'] for r in rr],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()})
    s.write(HERE/'FEATURE_ROLE_MANIFEST.json',{'items':manifest});files.append(HERE/'FEATURE_ROLE_MANIFEST.json')
    hashes={str(p.relative_to(ROOT)):s.sha(p) for p in files}
    for name in runs():assert hashes[str((FINE/'fits'/name/'best_model.pt').relative_to(ROOT))]==s.read(FINE/'fits'/name/'result.json')['checkpoint_sha256']
    protocol={'status':'LOCKED_AFTER_SOURCE_ONLY_API_RUNTIME_CHECK_BEFORE_FORMAL_REPLAY_AND_FEATURE_EXTRACTION',
              'root_protocol_sha256':s.sha(HERE.parent/'ROUND_PROTOCOL.json'),'planned_systems':runs(),'batch_size':batch,
              'runtime':'one fresh OS process per retained checkpoint per phase, MPS float32, CPU replay float32 4threads, eval/all dropout off/inference_mode, fixed padding32/64/128/256/512; synchronize and empty_cache each batch',
              'pooling':'model.model.last_hidden_state AFTER final_norm; mean attended non-special tokens, fallback attended tokens when no non-special token, L2 normalize; no hidden_states tuple[-1]',
              'tokenization':'official pinned tokenizer, max512 incl specials, right truncation; same unchanged full or exam text as training',
              'reference':'actual purged source training roles only; no source/target/reference group overlap',
              'source_replay':'reuse immutable v5 72 D_select row×run checks; compare CPU and MPS raw logits to saved MPS .01; normalized CPU/MPS pooled feature maxabs .001; record both processing repetitions',
              'pre_target_condition':'all24 source replay PASS and extraction-source complete, then source policies locked; no target encoder before both locks',
              'features':'features/{system}__{source_train|D_select|D_gate|target|MTCMB100}.npz: row_ids,groups,y,features float32; exact manifest order; file and tensor SHA retained',
              'classification':'all saved probabilities, predictions and thresholds are unchanged; new encoder logits never replace them',
              'stage_chronology':'Runtime stress and batch profile precede this extractor lock; analysis code lock can follow source extraction but must precede source geometry/cdf/policy outcomes; target encoding follows source-policy lock.',
              'counts':'81654 source feature record-processing +35340 target feature record-processing across models; not unique patients; additionally count all stress/replay/failed forwards',
              'all_targets_previously_seen':True,'exploratory':True,'new_training':0,'input_sha256':hashes}
    s.write(HERE/'EXTRACTION_PROTOCOL.json',protocol)
    s.write(HERE/'EXTRACTION_PROTOCOL_LOCK.json',{'protocol_sha256':s.sha(HERE/'EXTRACTION_PROTOCOL.json'),'extractor_script_sha256':s.sha(Path(__file__)),'before_formal_replay_and_feature_extraction':True})
    print(json.dumps({'status':'EXTRACTION_LOCK_READY_FOR_ROOT_REVIEW','systems':24,'batch':batch,'input_files':len(hashes),'protocol_sha256':s.sha(HERE/'EXTRACTION_PROTOCOL.json')}),flush=True)


def verify_lock(full=False):
    lock=s.read(HERE/'EXTRACTION_PROTOCOL_LOCK.json');assert lock['extractor_script_sha256']==s.sha(Path(__file__))
    protocol=s.read(HERE/'EXTRACTION_PROTOCOL.json');assert lock['protocol_sha256']==s.sha(HERE/'EXTRACTION_PROTOCOL.json')
    assert s.sha(HERE.parent/'ROUND_PROTOCOL.json')==protocol['root_protocol_sha256']
    if full:
        for path,digest in protocol['input_sha256'].items():assert s.sha(ROOT/path)==digest,path
    return protocol


def load_model(name):
    protocol=verify_lock();folder=FINE/'fits'/name
    assert s.sha(folder/'best_model.pt')==protocol['input_sha256'][str((folder/'best_model.pt').relative_to(ROOT))]
    config=AutoConfig.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False);config.num_labels=2;config.reference_compile=False
    torch.set_num_threads(4)
    model=AutoModelForSequenceClassification.from_config(config,trust_remote_code=False,attn_implementation='sdpa',dtype=torch.float32)
    loading=model.load_state_dict(torch.load(folder/'best_model.pt',map_location='cpu',weights_only=True),strict=True)
    assert not loading.missing_keys and not loading.unexpected_keys
    model.eval().requires_grad_(False)
    assert all(not m.training for m in model.modules()) and all(not p.requires_grad for p in model.parameters())
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False);assert tokenizer.truncation_side=='right'
    return model,tokenizer


def batchify(tokenizer,enc,indices,device):
    length=max(len(enc['input_ids'][i]) for i in indices);pad=next(n for n in [32,64,128,256,512] if n>=length)
    batch=tokenizer.pad({k:[enc[k][i] for i in indices] for k in ['input_ids','attention_mask']},padding='max_length',max_length=pad,return_tensors='pt')
    return {k:v.to(device) for k,v in batch.items()}


def replay(model,tokenizer,name):
    record=next(r for r in s.read(FINE/'review/cpu_replay_manifest.json') if r['run']==name)
    lookup={r['row_id']:r for r in role_data(record['condition'],'D_select')};rows=[lookup[r['row_id']] for r in record['source_replay_rows']]
    enc=tokenizer([r['text'] if record['view']=='full' else r['exam'] for r in rows],padding=False,truncation=True,max_length=512)
    saved=np.load(FINE/'fits'/name/'D_select_logits.npy')[[r['D_select_order_index'] for r in record['source_replay_rows']]]
    captured=[]
    def hook(m,args,out):captured.append(s.mean_features(out.last_hidden_state,batch,tokenizer).detach().cpu().numpy())
    handle=model.model.register_forward_hook(hook);batch=batchify(tokenizer,enc,list(range(3)),'cpu')
    with torch.inference_mode():cpu_logits=model(**batch).logits.detach().cpu().numpy()
    count_forward('source_replay','cpu',3)
    cpu_feature=captured.pop();model.to('mps');batch=batchify(tokenizer,enc,list(range(3)),'mps')
    with torch.inference_mode():mps_logits=model(**batch).logits.detach().cpu().numpy()
    count_forward('source_replay','mps',3)
    mps_feature=captured.pop();torch.mps.synchronize();torch.mps.empty_cache();handle.remove()
    cd=float(np.max(abs(cpu_logits-saved)));md=float(np.max(abs(mps_logits-saved)));fd=float(np.max(abs(cpu_feature-mps_feature)))
    assert cd<.01 and md<.01 and fd<.001,(name,cd,md,fd)
    record={'status':'PASS_SOURCE_REPLAY_CPU_MPS','system':name,'checkpoint_sha256':s.sha(FINE/'fits'/name/'best_model.pt'),
            'source_row_ids':[r['row_id'] for r in rows],'CPU_logits':cpu_logits.tolist(),'MPS_logits':mps_logits.tolist(),'saved_logits':saved.tolist(),
            'maxabs_CPU_saved_logit_difference':cd,'maxabs_MPS_saved_logit_difference':md,'maxabs_CPU_MPS_L2_feature_difference':fd,
            'CPU_MPS_replay_unique_row_run_checks':3,'new_encoder_forward_batches':2,'new_encoder_forward_record_processing_count':6,'target_forward_rows':0,
            'strict_load_eval_no_grad':True,'extraction_protocol_sha256':s.sha(HERE/'EXTRACTION_PROTOCOL.json')}
    (HERE/'source_replays').mkdir(exist_ok=True);s.write(HERE/'source_replays'/f'{name}.json',record)


def encode(model,tokenizer,name,role,batch_size):
    condition,view,seed=name.rsplit('__',2);rows=role_data(condition,role)
    path=HERE/'features'/f'{name}__{role}.npz';assert not path.exists(),path
    text=[r['text'] if view=='full' else r['exam'] for r in rows]
    enc=tokenizer(text,padding=False,truncation=True,max_length=512)
    order=sorted(range(len(rows)),key=lambda i:(len(enc['input_ids'][i]),i));result=np.zeros((len(rows),384),np.float32)
    batches=0;start=time.perf_counter()
    with torch.inference_mode():
        for offset in range(0,len(order),batch_size):
            ix=order[offset:offset+batch_size];batch=batchify(tokenizer,enc,ix,'mps')
            hidden=model.model(**batch).last_hidden_state;features=s.mean_features(hidden,batch,tokenizer).detach().cpu().numpy()
            count_forward(role,'mps',len(ix))
            assert np.isfinite(features).all() and max(abs(np.linalg.norm(features,axis=1)-1))<1e-5
            result[ix]=features;batches+=1
            del hidden,features,batch;torch.mps.synchronize();torch.mps.empty_cache()
            if batches%50==0:print(json.dumps({'system':name,'role':role,'processed':min(offset+batch_size,len(rows)),'records':len(rows),'seconds':time.perf_counter()-start}),flush=True)
    path.parent.mkdir(exist_ok=True);np.savez_compressed(path,row_ids=np.array([r['row_id'] for r in rows]),groups=np.array([r['dependence_group'] for r in rows]),y=np.array([r['target'] for r in rows]),features=result)
    record={'system':name,'role':role,'feature_path':str(path.relative_to(HERE)),'feature_sha256':s.sha(path),'float32_feature_tensor_sha256':hashlib.sha256(result.tobytes()).hexdigest(),
            'rows':len(rows),'dimensions':384,'encoder_forward_batches':batches,'encoder_forward_record_processing_count':len(rows),'seconds':time.perf_counter()-start,
            'new_target_encoder_forward_records':len(rows) if role in ['target','MTCMB100'] else 0,'extraction_protocol_sha256':s.sha(HERE/'EXTRACTION_PROTOCOL.json')}
    (HERE/'feature_records').mkdir(exist_ok=True);s.write(HERE/'feature_records'/f'{name}__{role}.json',record);print(json.dumps(record),flush=True)


def worker(name,phase):
    global LEDGER
    protocol=verify_lock();assert name in protocol['planned_systems']
    if phase=='target':
        lock=s.read(HERE/'SOURCE_FEATURES_COMPLETE.json');assert lock['status']=='PASS_ALL24_SOURCE_REPLAYS_AND_FEATURE_EXTRACTION'
        pl=s.read(HERE/'policies_lock.json');assert pl['policies_sha256']==s.sha(HERE/'policies.json')
    path=HERE/'forward_ledgers'/f'{name}__{phase}.json';assert not path.exists(),('Preserve previous ledger; explicit amended attempt needed',path)
    LEDGER={'status':'RUNNING','system':name,'phase':phase,'completed_encoder_forward_batches':0,
            'completed_encoder_forward_record_processing_count':0,'completed_source_encoder_forward_batches':0,
            'completed_source_encoder_forward_record_processing_count':0,'completed_target_encoder_forward_batches':0,
            'completed_target_encoder_forward_record_processing_count':0,'all_counts_are_processing_repetitions_not_patients':True}
    durable_ledger()
    try:
        model,tokenizer=load_model(name)
        if phase=='source':replay(model,tokenizer,name);roles=['source_train','D_select','D_gate']
        else:model.to('mps');roles=['target']+(['MTCMB100'] if name.startswith('internal_group_split__') else [])
        for role in roles:encode(model,tokenizer,name,role,protocol['batch_size'])
        del model;gc.collect();torch.mps.empty_cache();LEDGER['status']='COMPLETED';durable_ledger()
    except BaseException as exc:
        LEDGER['status']='FAILED';LEDGER['exception_type']=type(exc).__name__;LEDGER['exception']=str(exc)
        LEDGER['traceback']=traceback.format_exc();LEDGER['failed_call_internal_partial_GPU_work_not_measurable']=True
        durable_ledger();raise


def queue(phase):
    protocol=verify_lock(full=True)
    assert not (HERE/('SOURCE_FEATURES_COMPLETE.json' if phase=='source' else 'TARGET_FEATURES_COMPLETE.json')).exists()
    logs=HERE/'execution_logs';logs.mkdir(exist_ok=True)
    for name in protocol['planned_systems']:
        with (logs/f'{name}__{phase}.log').open('w') as log:
            completed=subprocess.run([sys.executable,str(Path(__file__)),'worker','--system',name,'--phase',phase],stdout=log,stderr=subprocess.STDOUT)
        assert completed.returncode==0,('Worker failed; preserve all outputs',name,phase,completed.returncode)
        print(json.dumps({'phase':phase,'completed_system':name}),flush=True)
    if phase=='source':
        replays=[s.read(HERE/'source_replays'/f'{name}.json') for name in protocol['planned_systems']]
        assert all(r['status']=='PASS_SOURCE_REPLAY_CPU_MPS' for r in replays)
        assert sum(r['CPU_MPS_replay_unique_row_run_checks'] for r in replays)==72
        target=HERE/'SOURCE_FEATURES_COMPLETE.json';status='PASS_ALL24_SOURCE_REPLAYS_AND_FEATURE_EXTRACTION'
    else:target=HERE/'TARGET_FEATURES_COMPLETE.json';status='COMPLETED_TARGET_FEATURE_EXTRACTION_PENDING_NUMERIC_VERIFICATION'
    records=[p for p in (HERE/'feature_records').glob('*.json') if (s.read(p)['role'] in ['source_train','D_select','D_gate'])==(phase=='source')]
    s.write(target,{'status':status,'systems':24,'feature_files':len(records),'encoder_feature_record_processing_count':sum(s.read(p)['rows'] for p in records),
                    'extraction_protocol_sha256':s.sha(HERE/'EXTRACTION_PROTOCOL.json'),'record_sha256':{str(p.relative_to(HERE)):s.sha(p) for p in records},
                    'replay_sha256':{str(p.relative_to(HERE)):s.sha(p) for p in (HERE/'source_replays').glob('*.json')} if phase=='source' else {},
                    'new_training':0,'all_counts_are_processing_repeats_not_patients':True})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','queue','worker']);p.add_argument('--system');p.add_argument('--phase',choices=['source','target']);a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='queue':queue(a.phase)
    else:worker(a.system,a.phase)
