"""Prespecified source-only throughput check; repeated source rows are not samples."""
from pathlib import Path
import os, sys, json, time, hashlib, gc
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'; os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0';os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import torch
from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer
import source_api_stress as s


def main():
    assert not (s.HERE/'SOURCE_BATCH_PROFILE_RESULT.json').exists()
    plan={'status':'LOCKED_SOURCE_ONLY_RUNTIME_PROFILE_BEFORE_FORWARD','candidates':[4,8,16],
          'repeats_each':3,'source':'same three prelocked D_select replay rows, repeated cyclically to batch size',
          'raw_logit_absolute_tolerance':.01,'L2_feature_absolute_tolerance':.001,
          'maximum_driver_GiB':8,'selection':'largest candidate passing both correctness tolerances and driver memory ceiling; no target or gate outcomes',
          'script_sha256':s.sha(Path(__file__)),'prior_stress_plan_sha256':s.sha(s.HERE/'SOURCE_API_STRESS_PLAN_LOCK.json'),
          'new_target_encoder_forward_rows':0}
    s.write(s.HERE/'SOURCE_BATCH_PROFILE_PLAN_LOCK.json',plan)
    r=s.read(s.FINE/'review/cpu_replay_manifest.json')[0];lookup={x['row_id']:x for x in s.load_data()}
    rows=[lookup[x['row_id']] for x in r['source_replay_rows']]
    tokenizer=AutoTokenizer.from_pretrained(s.MODEL,local_files_only=True,trust_remote_code=False)
    config=AutoConfig.from_pretrained(s.MODEL,local_files_only=True,trust_remote_code=False);config.num_labels=2;config.reference_compile=False
    torch.set_num_threads(4);model=AutoModelForSequenceClassification.from_config(config,attn_implementation='sdpa',dtype=torch.float32)
    model.load_state_dict(torch.load(s.FINE/'fits'/r['run']/'best_model.pt',map_location='cpu',weights_only=True),strict=True)
    model.eval().requires_grad_(False).to('mps')
    def padded(n):
        enc=tokenizer([rows[i%3]['text'] for i in range(n)],truncation=True,max_length=512,padding='max_length',return_tensors='pt')
        return {k:enc[k].to('mps') for k in ['input_ids','attention_mask']}
    capture=[]
    def hook(m,args,out):capture.append(s.mean_features(out.last_hidden_state,batch,tokenizer).detach().cpu().numpy())
    handle=model.model.register_forward_hook(hook)
    with torch.inference_mode():
        batch=padded(3);base_logits=model(**batch).logits.detach().cpu().numpy();base_features=capture.pop();torch.mps.synchronize()
        results=[]
        for n in [4,8,16]:
            batch=padded(n)
            for repeat in range(3):
                start=time.perf_counter();logits=model(**batch).logits.detach().cpu().numpy();features=capture.pop();torch.mps.synchronize();torch.mps.empty_cache()
                ix=np.arange(n)%3
                item={'batch_size':n,'repeat':repeat+1,'seconds':time.perf_counter()-start,
                      'maxabs_reference_logit_diff':float(np.max(abs(logits-base_logits[ix]))),
                      'maxabs_reference_L2_feature_diff':float(np.max(abs(features-base_features[ix]))),
                      'driver_GiB':torch.mps.driver_allocated_memory()/2**30}
                item['pass']=item['maxabs_reference_logit_diff']<.01 and item['maxabs_reference_L2_feature_diff']<.001 and item['driver_GiB']<=8
                results.append(item);print(json.dumps(item),flush=True)
    passed=[n for n in [4,8,16] if all(x['pass'] for x in results if x['batch_size']==n)]
    assert passed
    result={'status':'PASS_SOURCE_ONLY_RUNTIME_BATCH_PROFILE','plan_sha256':s.sha(s.HERE/'SOURCE_BATCH_PROFILE_PLAN_LOCK.json'),
            'selected_runtime_batch_size':max(passed),'results':results,'new_encoder_forward_batches':10,
            'new_encoder_forward_record_processing_count':87,'new_target_encoder_forward_rows':0,
            'counts_are_processing_repeats_not_patients':True}
    s.write(s.HERE/'SOURCE_BATCH_PROFILE_RESULT.json',result);handle.remove();del model;gc.collect();torch.mps.empty_cache()


if __name__=='__main__':main()
