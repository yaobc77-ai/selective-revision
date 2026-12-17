"""Frozen final-answer parsing for normal and thinking generation; no model imports."""
import re

END_MARKERS = ('<|im_end|>', '<|endoftext|>')


def parse_answer(text, mode, finish_reason):
    if mode not in {'R0', 'R2'}:
        raise ValueError('unknown generation mode')
    result = {'strict_prediction': None, 'recognized_prediction': None,
              'status': 'invalid_answer', 'format': None, 'final_text': None}
    if finish_reason == 'length':
        result['status'] = 'truncated'
        return result
    if finish_reason != 'stop':
        result['status'] = 'missing_stop'
        return result
    body = text.strip()
    if '<|im_start|>' in body:
        result['status'] = 'unexpected_control_token'
        return result
    while any(body.endswith(end) for end in END_MARKERS):
        body = next(body[:-len(end)].rstrip() for end in END_MARKERS if body.endswith(end))
    if mode == 'R2':
        if body.count('</think>') != 1:
            result['status'] = 'missing_or_multiple_final_boundary'
            return result
        body = body.split('</think>', 1)[1].strip()
    elif '<think>' in body or '</think>' in body:
        result['status'] = 'unexpected_thinking'
        return result
    if '<think>' in body or any(token in body for token in END_MARKERS):
        result['status'] = 'unexpected_control_token'
        return result
    result['final_text'] = body
    if body in {'true', 'false'}:
        result.update(strict_prediction=int(body == 'true'),
                      recognized_prediction=int(body == 'true'), status='ok', format='strict')
        return result
    # A fixed secondary endpoint accepts a complete answer expression, or a
    # clearly marked final line. It never searches the thinking segment.
    bare = r'(?:\*\*)?(true|false)(?:\*\*)?[.!]?'
    labelled = r'(?:final\s+answer|answer|the\s+(?:final\s+)?answer\s+is)\s*[:=]?\s*' + bare
    boxed = r'\\boxed\{(true|false)\}[.!]?'
    candidates = []
    for pattern in (bare, labelled, boxed):
        match = re.fullmatch(pattern, body, re.I)
        if match:
            candidates.append(match.group(1).lower())
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    explicit = []
    for line in lines:
        for pattern in (bare, labelled, boxed):
            match = re.fullmatch(pattern, line, re.I)
            if match:
                explicit.append(match.group(1).lower())
    if len(set(explicit)) > 1:
        result['status'] = 'ambiguous_final_answer'
        return result
    if lines:
        for pattern in (labelled, boxed):
            match = re.fullmatch(pattern, lines[-1], re.I)
            if match:
                candidates.append(match.group(1).lower())
    if len(set(candidates)) == 1:
        result.update(recognized_prediction=int(candidates[0] == 'true'),
                      status='recognized_non_strict', format='predeclared_expression')
    elif len(set(candidates)) > 1:
        result['status'] = 'ambiguous_final_answer'
    return result
