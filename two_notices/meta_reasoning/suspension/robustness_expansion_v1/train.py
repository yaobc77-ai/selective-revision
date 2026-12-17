"""Version and scheduler checks. The job owner and project are supplied by the receiving site."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
import pwd
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

from .engine import QwenAdapterBackend, record_failure, register_run, run_one, validate_material, write
from .gpu_engineering import PROFILES, device_record, training_gate


def verify_runtime_versions():
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'PYTHONNOUSERSITE'):
        if os.environ.get(key) != '1':
            raise PermissionError('offline isolated runtime required')
    expected_versions = {'causal-conv1d': '1.7.0', 'fla-core': '0.4.2', 'flash-attn': '2.8.3',
        'flash-linear-attention': '0.4.2', 'peft': '0.20.0', 'tokenizers': '0.22.2',
        'torch': '2.8.0+cu128', 'transformers': '5.13.0', 'triton': '3.4.0'}
    if {k: importlib.metadata.version(k) for k in expected_versions} != expected_versions:
        raise ValueError('runtime differs from verified pinned Qwen environment')
    return expected_versions


def verify_qwen_runtime(profile='qwen27b'):
    expected_versions = verify_runtime_versions()
    import torch
    return {'versions': expected_versions, 'assigned_device': device_record(torch,profile)}


def scheduler_gate(output, required_seconds, profile='qwen27b'):
    spec = PROFILES[profile]
    jid = os.environ.get('JOB_ID', '')
    if not jid.isdigit() or os.environ.get('NSLOTS') != '8':
        raise PermissionError('a registered eight-slot SCC job is required')
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not device or ',' in device or device == '-1':
        raise PermissionError('one visible GPU required for this LoRA worker')
    output.mkdir(parents=True, exist_ok=False)
    result = subprocess.run(['qstat', '-j', jid], capture_output=True, text=True, timeout=30,
                            env={**os.environ, 'TZ': 'UTC', 'LC_ALL': 'C'}, check=True)
    (output/'qstat_job.txt').write_text(result.stdout, encoding='utf8')
    fields = {}
    for line in result.stdout.splitlines():
        if ':' in line:
            key, value = line.split(':', 1)
            fields[key.strip()] = value.strip()
    if fields.get('job_number') != jid or fields.get('owner') != pwd.getpwuid(os.getuid()).pw_name or fields.get('project') != os.environ['SCC_PROJECT']:
        raise PermissionError('native job identity/project differs')
    resources = dict(x.split('=', 1) for x in fields['hard resource_list'].split(',') if '=' in x)
    value = resources.get('h_rt', '')
    if not re.fullmatch(r'\d+(?::\d{2}){0,2}', value):
        raise ValueError('invalid native runtime')
    seconds = sum(int(x)*60**i for i, x in enumerate(reversed(value.split(':'))))
    if resources.get('gpus') != '1' or seconds != required_seconds:
        raise PermissionError('native GPU count/runtime differs from this finite job registration')
    if (resources.get('gpu_c', resources.get('gpu_compute_capability')) != '8.0' or resources.get('gpu_memory') != spec['native_memory']
            or resources.get('gpu_type') not in (*spec['models'],spec['union'])):
        raise PermissionError('native memory/compute/model pool differs from reviewed resources')
    snapshot = subprocess.run(['qstat', '-xml', '-u', pwd.getpwuid(os.getuid()).pw_name], capture_output=True, text=True, timeout=30,
                             env={**os.environ, 'TZ': 'UTC', 'LC_ALL': 'C'}, check=True)
    (output/'qstat.xml').write_text(snapshot.stdout, encoding='utf8')
    matches = [node for node in ET.fromstring(snapshot.stdout).iter('job_list')
               if node.findtext('JB_job_number') == jid]
    if (len(matches) != 1 or matches[0].get('state') != 'running'
            or matches[0].findtext('state') != 'r'
            or not matches[0].findtext('queue_name', '').startswith(spec['queues'])):
        raise PermissionError('current job is not a single running registered shared GPU allocation')
    start = matches[0].findtext('JAT_start_time', '')
    if not re.search(r'(?:Z|[+-]\d{2}:\d{2})$', start):
        start += '+00:00'
    started = datetime.fromisoformat(start.replace('Z', '+00:00'))
    remaining = started.timestamp()+seconds-time.time()
    if remaining <= 180 or started.timestamp() > time.time():
        raise TimeoutError('allocation elapsed time leaves no safe execution margin')
    record = {'status': 'passed', 'job_id': jid, 'owner': fields['owner'], 'project': fields['project'],
              'hostname': socket.gethostname(), 'resources': resources, 'GPU_cards': 1,
              'hard_runtime_seconds': seconds, 
              'allocation_start_UTC': started.isoformat(), 'remaining_seconds': remaining,
              'native_final_qacct_required': True, 'automatic_resubmit': False,'resource_profile':profile}
    write(output/'gate.json', record)
    return record

