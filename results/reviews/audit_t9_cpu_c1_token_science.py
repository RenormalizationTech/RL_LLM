"""Independent literal token metadata audit, no tokenizer/native/product imports."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[2]
def S(b):return hashlib.sha256(b).hexdigest()
def inspect(row):
    if type(row)is not list: return {'accept':False,'reason':'token_type_or_range'}
    if len(row)>8:return {'accept':False,'reason':'completion_length_bound'}
    if any(type(t)is not int or not 0<=t<101 for t in row):return {'accept':False,'reason':'token_type_or_range'}
    if not row:return {'accept':False,'reason':'incomplete_generation'}
    if 1 in row:
        length=row.index(1)+1
        if any(t!=0 for t in row[length:]):return {'accept':False,'reason':'non_padding_after_eos'}
        stop='eos';truncated=False
    else:
        if len(row)!=8:return {'accept':False,'reason':'incomplete_generation'}
        length=8;stop='length';truncated=True
    alphabet=[9,10,13]+list(range(32,127));id_to_ascii={j+3:chr(c)for j,c in enumerate(alphabet)}
    raw=''.join(id_to_ascii[t]for t in row[:length]if t>=3)
    return dict(accept=True,effective_ids=row[:length],generated_length=length,completion_mask=[int(j<length)for j in range(len(row))],raw_ascii=raw,raw_sha256=S(raw.encode('ascii')),termination=stop,truncated=truncated)
def main():
    p=ROOT/'results/reviews/t9_cpu_c1_token_reference.json';d=json.loads(p.read_bytes())
    assert S((ROOT/'results/reviews/prepare_t9_cpu_c1_token_reference.py').read_bytes())==d['source_sha256']
    design=(ROOT/'results/reviews/t9_cpu_c1_trainer_design_v2.json').read_bytes();assert S(design)==d['design_sha256']
    prompt=json.loads(design)['public_task']['prompt_ascii'];alphabet=[9,10,13]+list(range(32,127))
    assert d['alphabet_codepoints']==alphabet and len(alphabet)+3==101
    b=(ROOT/d['prompt_ids_path']).read_bytes();ids=json.loads(b)
    assert json.dumps(ids,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()==b and S(b)==d['prompt_ids_file_sha256']
    expected=[alphabet.index(ord(c))+3 for c in prompt]
    assert expected==ids and len(ids)==1618==d['prompt_token_count'] and S(prompt.encode('ascii'))==d['prompt_sha256']
    assert ''.join(chr(alphabet[t-3])for t in ids)==prompt and all(3<=t<=100 for t in ids)
    positives=0
    for v in d['vectors']:
        actual=inspect(v['rectangular_row']);assert actual['accept']==v['expected_accept'],v['name']
        if actual['accept']:
            positives+=1
            for k,value in actual.items():
                if k!='accept':assert value==v[k],(v['name'],k,value,v[k])
        else:assert actual['reason']==v['expected_reason'],v['name']
    assert positives==7 and len(d['vectors'])==14
    extras=[('extra_EOS_after_first',[39,1,1,0],False,'non_padding_after_eos'),('float_token_id',[39.0,1],False,'token_type_or_range'),('all_PAD_at_cap',[0]*8,True,'length'),('PAD_before_EOS',[0,1],True,'eos'),('visible_short_but_eight_generated',[39,40,0,0,0,0,0,0],True,'length')]
    results=[]
    for name,row,accept,reason in extras:
        actual=inspect(row);assert actual['accept']==accept and actual['termination'if accept else'reason']==reason,name
        results.append(dict(name=name,rectangular_row=row,expected=actual))
    same=[v for v in d['vectors']if v['name'].startswith('same_raw')]
    assert len(same)==2 and same[0]['raw_sha256']==same[1]['raw_sha256']and same[0]['effective_ids']!=same[1]['effective_ids']
    return dict(status='passed',original_literal_vectors=14,positives=7,negatives=7,prompt_characters_and_IDs=1618,same_raw_distinct_token_identity=True,supplementary_software_metadata_cases=results,native_imports=False,model_or_tokenizer_calls=False)
if __name__=='__main__':print(json.dumps(main(),indent=2,sort_keys=True))
