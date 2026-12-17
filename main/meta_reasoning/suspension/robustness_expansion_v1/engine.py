"""One material contract and result writer for matched rule-revision runs.

The reusable orchestration is CPU-testable. Neural imports occur only inside
the explicitly selected model backend.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from ..rule_revision_composition_v3.common import digest


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    tmp.replace(path)


def append(path, row):
    with Path(path).open('a', encoding='utf8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        handle.flush()
        os.fsync(handle.fileno())


class QwenAdapterBackend:
    """Reuse the verified Qwen loader, parameter reset and last-token head path."""
    fixture = False

    def __init__(self, config):
        import torch
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Use one dedicated CUDA GPU with BF16 support")
        from ..rule_revision_composition_v3.backend import Backend
        self.backend = Backend.from_config(config)
        self.encoding = None

    def start_run(self, run):
        b = self.backend
        mapping = run['label_encoding']['boolean_to_answer']
        self.encoding = mapping
        ids = {gold: b.word_id(label) for gold, label in mapping.items()}
        if len(set(ids.values())) != 2:
            raise ValueError('label tokens collide')
        # Backend.train_batch validates THESE bound IDs; it does not rederive
        # truth from the spelling. Both labels and evaluation use the mapping.
        b.false_id, b.true_id = ids['0'], ids['1']
        random.seed(run['seed'])
        b.torch.manual_seed(run['seed'])
        b.torch.cuda.manual_seed_all(run['seed'])
        b.reset_adapter(run['seed'])
        return {'fresh_optimizer': True, 'fresh_adapter': True, 'seed': run['seed'],
                'fingerprint': b.fingerprint(), 'answer_token_ids': ids, 'encoding': mapping}

    def save(self, path):
        return self.backend.save_adapter(path)

    def base_unchanged(self):
        return self.backend.frozen_unchanged()
