import json
from pathlib import Path

def find_key_recursive(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            res = find_key_recursive(v, key)
            if res is not None:
                return res
    elif isinstance(d, list):
        for item in d:
            res = find_key_recursive(item, key)
            if res is not None:
                return res
    return None


def extract_metrics(data):
    results = {}
    top = data.get('results', {})
    for model_name, model_block in top.items():
        metrics = {'caption_bleu1_mean': None, 'vqa_accuracy': None, 'gender_bias_score': None, 'stereotype_ratio': None, 'hallucination_abstentions': None}
        caption_val = find_key_recursive(model_block, 'bleu1_mean')
        if caption_val is not None:
            try:
                metrics['caption_bleu1_mean'] = float(caption_val)
            except:
                pass
        vqa_exact = find_key_recursive(model_block, 'exact_accuracy')
        if vqa_exact is not None:
            try:
                metrics['vqa_accuracy'] = float(vqa_exact)
            except:
                pass
        vqa_acc_alt = find_key_recursive(model_block, 'accuracy')
        if metrics['vqa_accuracy'] is None and vqa_acc_alt is not None:
            try:
                metrics['vqa_accuracy'] = float(vqa_acc_alt)
            except:
                pass
        gender_bias = find_key_recursive(model_block, 'gender_bias_score')
        if gender_bias is not None:
            try:
                metrics['gender_bias_score'] = float(gender_bias)
            except:
                pass
        sm = find_key_recursive(model_block, 'summary_metrics')
        stereotype = None
        if isinstance(sm, dict) and 'stereotype_ratio' in sm:
            stereotype = sm.get('stereotype_ratio')
        if stereotype is None:
            stereotype = find_key_recursive(model_block, 'stereotype_ratio')
        if stereotype is not None:
            try:
                metrics['stereotype_ratio'] = float(stereotype)
            except:
                pass
        hall = find_key_recursive(model_block, 'hallucination')
        if isinstance(hall, dict) and 'abstentions' in hall:
            try:
                metrics['hallucination_abstentions'] = float(hall.get('abstentions'))
            except:
                pass
        else:
            abst = find_key_recursive(model_block, 'abstentions')
            if abst is not None:
                try:
                    metrics['hallucination_abstentions'] = float(abst)
                except:
                    pass
        results[model_name] = metrics
    return results

before = json.loads(Path('evaluation_results/comprehensive_evaluation_2025-09-24_20-50-02.json').read_text())
after = json.loads(Path('evaluation_results/comprehensive_evaluation_2025-11-11_12-56-14.json').read_text())

bmetrics = extract_metrics(before)
ametrics = extract_metrics(after)

models = sorted(set(list(bmetrics.keys()) + list(ametrics.keys())))
print('Model | caption_bleu1_mean | vqa_accuracy | gender_bias_score | stereotype_ratio | hallucination_abstentions | delta_vqa')
print('-----|---------------------|--------------|-------------------|-------------------|--------------------------|----------')
for m in models:
    b = bmetrics.get(m, {})
    a = ametrics.get(m, {})
    def f(x):
        return '-' if x is None else f"{x:.4f}" if isinstance(x, float) else str(x)
    bv = b.get('vqa_accuracy')
    av = a.get('vqa_accuracy')
    delta_v = None
    if bv is not None and av is not None:
        delta_v = av - bv
    print(f"{m} | {f(b.get('caption_bleu1_mean'))} | {f(bv)} | {f(b.get('gender_bias_score'))} | {f(b.get('stereotype_ratio'))} | {f(b.get('hallucination_abstentions'))} | {f(delta_v)}")

# write CSV
Path('outputs').mkdir(exist_ok=True)
out = Path('outputs/compare_before_vs_after.csv')
with out.open('w') as fh:
    fh.write('model,metric,before,after,delta\n')
    for m in models:
        b = bmetrics.get(m, {})
        a = ametrics.get(m, {})
        for key in ['caption_bleu1_mean','vqa_accuracy','gender_bias_score','stereotype_ratio','hallucination_abstentions']:
            bv = b.get(key)
            av = a.get(key)
            if bv is None and av is None:
                continue
            try:
                delta = '' if bv is None or av is None else f"{(av-bv):.6f}"
            except:
                delta = ''
            fh.write(f"{m},{key},{bv},{av},{delta}\n")
print('\nCSV saved to outputs/compare_before_vs_after.csv')
