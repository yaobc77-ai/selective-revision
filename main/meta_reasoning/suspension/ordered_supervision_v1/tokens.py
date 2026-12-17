"""Actual tokenizer checks shared by CPU preflight and the neural worker."""
from collections import Counter
import re
from .contract import require, response, format_prompt, SOURCE_END
from ..rule_revision_composition_v3.common import digest


def encode(tokenizer, text):
    return list(tokenizer.encode(text, add_special_tokens=False))


def render(tokenizer, config, prompt):
    return tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
        add_generation_prompt=True, **config['model']['chat_template_kwargs'])


def layout(tokenizer, config, prompt, target):
    rendered = render(tokenizer, config, prompt)
    answer = config['model'].get('answer_prefix', '') + target
    prefix = encode(tokenizer, rendered)
    complete = encode(tokenizer, rendered + answer)
    require(complete[:len(prefix)] == prefix and len(complete) > len(prefix), 'prompt/response token boundary changed')
    require(len(prefix) <= config['menu']['max_input_tokens'] and
            len(prefix)+64 <= config['menu']['max_sequence_tokens'] and
            len(complete) <= config['menu']['max_sequence_tokens'], 'no truncation allowed')
    return {'input_ids': complete[:-1], 'target_positions': list(range(len(prefix)-1, len(complete)-1)),
            'target_ids': complete[len(prefix):], 'prompt_tokens': len(prefix),
            'supervised_tokens': len(complete)-len(prefix), 'EOS_labels': 0, 'prompt_labels': 0}


def audit(package, tokenizer, cache=None):
    cache = {} if cache is None else cache
    run = package['run']; cfg = package['backend_config']
    cfg_digest = digest(cfg)
    def summary(prompt, target):
        key = (cfg_digest, prompt, target)
        if key not in cache:
            value = layout(tokenizer, cfg, prompt, target)
            cache[key] = (value['supervised_tokens'], value['prompt_tokens'], digest(value['target_ids']), digest(value['input_ids']))
        return cache[key]
    counts, labels, lengths = [], Counter(), []
    bindings = []
    for row in [r for b in run['batches'] for r in b] + package['evaluation_requests']:
        n, plen, target_sha, input_sha = summary(row['prompt'], row['structured_target'])
        bindings.append([row['prompt_sha256'], n, plen, target_sha, input_sha])
        lengths.append(plen)
        if 'sample_id' in row:
            counts.append(n)
            labels.update(re.findall(r'\b(false|true)\b', row['structured_target']))
    # The same delimiter-separated target fields are checked on every actual
    # training row, in both orders, even for models not running answer-first.
    order_checks = 0
    for batch in run['batches']:
        for row in batch:
            a = response(row['reference_group_truths'], row['target'], 'cot_B')
            b = response(row['reference_group_truths'], row['target'], 'ans_first_B')
            # The instruction can differ by order. Count the response suffix
            # against its own literal assistant boundary for both prompts.
            prompt = row['prompt']
            if not run['recipe'].startswith('direct_'):
                prompt = prompt[:prompt.rfind('Report every listed support group or review packet')] + SOURCE_END
            la = summary(format_prompt(prompt, 'cot_B', row['group_count']), a)
            lb = summary(format_prompt(prompt, 'ans_first_B', row['group_count']), b)
            require(la[0] == lb[0], 'answer order changed actual supervised token count')
            require(Counter(re.findall(r'\b(false|true)\b', a)) == Counter(re.findall(r'\b(false|true)\b', b)), 'answer order changed label counts')
            order_checks += 1
    return {'status': 'passed', 'run_id': run['run_id'], 'model_id': cfg['model']['model_id'],
            'revision': cfg['model']['revision'], 'total_training_response_tokens': sum(counts),
            'training_response_tokens_per_example': counts, 'training_label_occurrences': dict(labels),
            'minimum_prompt_tokens': min(lengths), 'maximum_prompt_tokens': max(lengths),
            'all_material_row_bindings_sha256': digest(bindings), 'material_rows': len(bindings),
            'actual_answer_order_per_row_token_equality_checks': order_checks,
            'EOS_and_prompt_labels': 0, 'loss': package['loss'], 'model_loads': 0, 'GPU_jobs': 0}
