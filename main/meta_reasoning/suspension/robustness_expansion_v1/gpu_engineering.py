"""Assigned-device engineering; it never changes the registered science recipe.

The three diagnostic updates are discarded by resetting the adapter and optimizer.
Every real run still starts from its registered seed and takes exactly600 updates.
"""
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

from .engine import write

TOLERANCE = 1e-5
def parity(wrapper, rows):
    b, t = wrapper.backend, wrapper.backend.torch
    checks, timings = [], []
    b.model.eval()
    for row in rows:
        ids = b.encode(row['prompt'], 'R0')
        tensors, mask = b._padded([ids])
        t.cuda.synchronize()
        before = time.monotonic()
        with t.no_grad(), b._context():
            manual = b._answer_logits([ids])[0].float()
        t.cuda.synchronize()
        timings.append(time.monotonic()-before)
        with t.no_grad(), b._context():
            standard = b.model(input_ids=tensors, attention_mask=mask, use_cache=False,
                               return_dict=True, logits_to_keep=1).logits[0,-1].float()
        delta = float((manual-standard).abs().max())
        passed = (math.isfinite(delta) and delta <= TOLERANCE
                  and int(manual.argmax()) == int(standard.argmax())
                  and bool(manual[b.true_id] >= manual[b.false_id]) == bool(standard[b.true_id] >= standard[b.false_id]))
        checks.append({'id': row.get('id'), 'tokens': len(ids), 'max_abs_logit_difference': delta,
                       'tolerance': TOLERANCE, 'passed': passed})
    return checks, timings
