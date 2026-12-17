"""Source-only API/runtime feasibility; never encodes a target record."""
from pathlib import Path
import gc, hashlib, json, os, sys, time
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FINE = ROOT/'PDS_v5_robustness_20261024/finetuned_replication'
MODEL = ROOT/'PDS_text_research_20261021/mmBERT_admission/model'
sys.path.insert(0, str(ROOT/'PDS_Q1_strengthening_20261023'))
from analysis_common import load_data


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def write(path, obj): path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def mean_features(hidden, batch, tokenizer):
    mask = batch['attention_mask'].bool()
    for special in tokenizer.all_special_ids: mask &= batch['input_ids'] != special
    empty = ~mask.any(dim=1)
    mask[empty] = batch['attention_mask'][empty].bool()
    means = (hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1).clamp_min(1).unsqueeze(-1)
    return torch.nn.functional.normalize(means, dim=1)


def main():
    assert not (HERE/'SOURCE_API_STRESS_RESULT.json').exists(), 'Preserve previous stress results'
    proposal = read(HERE/'PROTOCOL_PROPOSAL.json')
    assert sha(HERE.parent/'ROUND_PROTOCOL.json') == proposal['root_round_protocol_sha256']
    record = read(FINE/'review/cpu_replay_manifest.json')[0]
    assert record['run'] == 'internal_group_split__full__20261024'
    rows = {r['row_id']:r for r in load_data()}
    chosen = [rows[r['row_id']] for r in record['source_replay_rows']]
    assert all(r['group_split']=='dev' for r in chosen)
    assert all(int(hashlib.sha256(f'20261024|gate-split|{r["dependence_group"]}'.encode()).hexdigest()[:16],16)%2==0 for r in chosen)
    folder = FINE/'fits'/record['run']
    plan = {'status':'SOURCE_ONLY_STRESS_LOCKED_BEFORE_FORWARD','root_round_protocol_sha256':sha(HERE.parent/'ROUND_PROTOCOL.json'),
            'proposal_sha256':sha(HERE/'PROTOCOL_PROPOSAL.json'),'script_sha256':sha(Path(__file__)),
            'run':record['run'],'source_row_ids':[r['row_id'] for r in chosen],
            'source_replay_manifest_sha256':sha(FINE/'review/cpu_replay_manifest.json'),
            'checkpoint_sha256':sha(folder/'best_model.pt'),
            'source_raw_logit_abs_tolerance':.01,'CPU_MPS_L2_mean_feature_abs_tolerance':.001,
            'planned_CPU_batches':1,'planned_MPS_batches':8,'source_records_per_batch':3,
            'new_target_encoder_forwards':0,'source_only_runtime_selection_not_scientific_outcome_selection':True,
            'hidden':'base model last_hidden_state after final_norm; hidden_states[-1] is pre-final_norm in installed implementation and is not used',
            'padding_buckets':[32,64,128,256,512],'MPS_batch_size':3,'cpu_threads':4}
    assert plan['checkpoint_sha256']==read(folder/'result.json')['checkpoint_sha256']
    write(HERE/'SOURCE_API_STRESS_PLAN_LOCK.json',plan)
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    assert tokenizer.truncation_side=='right'
    enc=tokenizer([r['text'] for r in chosen],padding=False,truncation=True,max_length=512)
    length=max(len(x) for x in enc['input_ids'])
    padded=next(n for n in [32,64,128,256,512] if n>=length)
    batch=tokenizer.pad({k:enc[k] for k in ['input_ids','attention_mask']},padding='max_length',max_length=padded,return_tensors='pt')
    config=AutoConfig.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    config.num_labels=2; config.reference_compile=False
    model=AutoModelForSequenceClassification.from_config(config,trust_remote_code=False,attn_implementation='sdpa',dtype=torch.float32)
    loading=model.load_state_dict(torch.load(folder/'best_model.pt',map_location='cpu',weights_only=True),strict=True)
    assert not loading.missing_keys and not loading.unexpected_keys
    model.eval().requires_grad_(False)
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    assert all(not m.training for m in model.modules() if isinstance(m,torch.nn.Dropout))
    saved=np.load(folder/'D_select_logits.npy')[[r['D_select_order_index'] for r in record['source_replay_rows']]]
    captures=[]
    def capture(module, args, output): captures.append(mean_features(output.last_hidden_state,current_batch,tokenizer).detach().cpu().numpy())
    handle=model.model.register_forward_hook(capture)
    started=time.perf_counter(); current_batch=batch
    with torch.inference_mode(): cpu_logits=model(**current_batch).logits.detach().cpu().numpy()
    cpu_feature=captures.pop(); cpu_seconds=time.perf_counter()-started
    cpu_diff=float(np.max(np.abs(cpu_logits-saved))); assert cpu_diff<.01,cpu_diff
    assert torch.backends.mps.is_available()
    model.to('mps'); current_batch={k:v.to('mps') for k,v in batch.items()}
    steps=[]
    with torch.inference_mode():
        for step in range(8):
            started=time.perf_counter(); logits=model(**current_batch).logits.detach().cpu().numpy()
            feature=captures.pop(); torch.mps.synchronize(); torch.mps.empty_cache()
            logit_difference=float(np.max(np.abs(logits-saved)))
            feature_difference=float(np.max(np.abs(feature-cpu_feature)))
            norm_error=float(np.max(np.abs(np.linalg.norm(feature,axis=1)-1)))
            assert np.isfinite(feature).all() and feature.shape==(3,384)
            assert logit_difference<.01 and feature_difference<.001 and norm_error<1e-5
            steps.append({'step':step+1,'seconds':time.perf_counter()-started,'maxabs_saved_logit_diff':logit_difference,
                          'maxabs_CPU_feature_diff':feature_difference,'max_L2_norm_error':norm_error,
                          'current_allocated_GiB':torch.mps.current_allocated_memory()/2**30,
                          'driver_allocated_GiB':torch.mps.driver_allocated_memory()/2**30})
            print(json.dumps(steps[-1]),flush=True)
    handle.remove()
    result={'status':'PASS_SOURCE_ONLY_API_RUNTIME_STRESS','stress_plan_sha256':sha(HERE/'SOURCE_API_STRESS_PLAN_LOCK.json'),
            'strict_state_dict_load':True,'eval_all_dropout_disabled':True,'post_final_norm_base_last_hidden_state':True,
            'source_sample_rows':3,'CPU_raw_logits':cpu_logits.tolist(),'CPU_maxabs_saved_logit_diff':cpu_diff,
            'CPU_seconds':cpu_seconds,'padded_length':padded,'MPS_steps':steps,
            'new_encoder_forward_batches':9,'new_encoder_forward_record_processing_count':27,
            'new_target_encoder_forward_batches':0,'new_target_encoder_forward_record_processing_count':0,
            'no_saved_probabilities_changed':True,'new_scientific_gate_outcomes':0,
            'runtime_recommendation':'MPS batch4 fresh checkpoint process, fixed padding buckets, synchronize and empty_cache each batch; formal all24 source72 replay before target features',
            'processing_counts_are_not_patients_or_independent_samples':True}
    write(HERE/'SOURCE_API_STRESS_RESULT.json',result)
    print(json.dumps({'status':result['status'],'max_CPU_MPS_feature_difference':max(x['maxabs_CPU_feature_diff'] for x in steps),'target_forward_records':0}),flush=True)
    del model;gc.collect();torch.mps.empty_cache()


if __name__=='__main__': main()
