"""Local release of the archived notice-only runner. See README for changes."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import time
import traceback

from . import no_main_readings as R
from .no_common import HERE, NAME, v3
from .portable import StopBudget, now, make_plan

REQUEST_KEYS = ['model', 'rule', 'group', 'family_id', 'query_id', 'condition', 'stated', 'target']
SCORE_KEYS = ['family_id', 'query_id', 'condition']
PLAN_FILE = 'design.json'


class Session:
    def __init__(self, packet, out, start, backend_factory=None, tokenizer_factory=None, clock=time.monotonic):
        common = v3('common')
        self.read, self.write, self.sha = common.read, common.write, common.sha
        self.packet, self.out, self.start, self.clock = packet, out, start, clock
        self.backend_factory, self.tokenizer_factory = backend_factory, tokenizer_factory
        self.module = packet / 'meta_reasoning/suspension' / NAME
        self.plan = make_plan(packet)
        self.by_id = {r['id']: r for r in self.plan['requests']}
        self.batch_size = self.plan['generation']['batch_size']
        self.step_seconds = []
        self.stage_rows = {}                    # (stage, tag) -> generated rows, for the on-the-spot stage-1 verdict
        self.usage = dict(scoring_sequences_attempted=0, scoring_sequences_completed=0,
                          generation_sequences_attempted=0, generation_sequences_completed=0,
                          input_tokens_attempted=0, generated_tokens=0)
        self.receipt = dict(
            protocol=self.plan['protocol'], stage=self.plan['stage'], plan_version=self.plan['version'],
            plan_sha256=self.sha(self.module / PLAN_FILE), 
            source=self.plan['source'], job_id=os.environ.get('JOB_ID'), status='initializing', phase='preflight',
            started_at_utc=now(), caps=self.plan['caps'], usage=self.usage, phases={}, scored=[], stage1={},
            batches={}, automatic_retries=0,
            generation=dict(batch_size=self.batch_size, out_of_memory_fallback=False, step_seconds_max=None,
                            padding=None, stopped=None, stopped_at=None))
        self.genlog = (out / 'generations.jsonl').open('x', encoding='utf-8', buffering=1)
        self.scores = (out / 'scores.jsonl').open('x', encoding='utf-8', buffering=1)
        self.persist()

    # ------------------------------------------------------------------ bookkeeping
    def elapsed(self):
        return self.clock() - self.start

    def persist(self):
        self.receipt['elapsed_seconds'] = self.elapsed()
        self.receipt['last_update_utc'] = now()
        self.write(self.out / 'receipt.json', self.receipt)
        self.write(self.out / 'status.json', {k: self.receipt[k] for k in
                                               ['status', 'phase', 'elapsed_seconds', 'last_update_utc', 'usage', 'stage1']})

    def phase(self, name):
        self.receipt['phase'] = name
        self.receipt['phases'][name] = dict(started_elapsed=self.elapsed())
        self.persist()

    def check(self, inputs=0, generations=0, outputs=0, scoring=0):
        cap, u = self.plan['caps'], self.usage
        if self.elapsed() >= cap['runtime_seconds']:
            raise StopBudget('whole-process runtime limit')
        if u['scoring_sequences_attempted'] + scoring > cap['scoring_sequences']:
            raise StopBudget('scoring_sequences cap')
        if u['generation_sequences_attempted'] + generations > cap['generation_sequences']:
            raise StopBudget('generation_sequences cap')
        if u['generated_tokens'] + outputs > cap['generated_tokens']:
            raise StopBudget('generated_tokens cap')
        u['input_tokens_attempted'] += inputs

    # ------------------------------------------------------------------ thinking generation (as in the pilot)
    def calls_for(self, request_ids):
        pairs = [(self.by_id[i], self.backend.encode(self.by_id[i]['prompt'], 'R2')) for i in request_ids]
        return [pairs[i:i + self.batch_size] for i in range(0, len(pairs), self.batch_size)]

    def forecast_fits(self, calls):
        """Worst case for `calls` more model calls, from the slowest per-token time seen in a long call."""
        gen, cap = self.plan['generation'], self.plan['caps']
        step = max(self.step_seconds) if self.step_seconds else gen['first_batch_step_seconds']
        need = calls * gen['max_new_tokens'] * step * gen['forecast_margin']
        return need <= cap['runtime_seconds'] - cap['finalisation_reserve_seconds'] - self.elapsed()

    def generate(self, request_ids, batch, tag):
        gen = self.plan['generation']
        queue, rows = self.calls_for(request_ids), []
        while queue:
            call = queue.pop(0)
            chunk, ids = [r for r, _ in call], [x for _, x in call]
            self.check(inputs=sum(map(len, ids)), generations=len(chunk), outputs=len(chunk) * gen['max_new_tokens'])
            self.usage['generation_sequences_attempted'] += len(chunk)
            self.receipt['phase'] = f'{batch["id"]}:{chunk[0]["id"]}'
            self.persist()
            began = self.clock()
            meta = dict(run_id=tag, seed=batch['seed'], state='base' if tag == 'base' else 'terminal', readout='R2',
                        stage=batch['stage'], plan_batch=batch['id'], batch_id=f'{batch["id"]}:{chunk[0]["id"]}')
            degrade = False
            try:
                answers = self.backend.generate_many(ids, max_new_tokens=gen['max_new_tokens'])
                if len(answers) != len(chunk):
                    raise RuntimeError('backend output count mismatch')
            except BaseException as exc:
                failed = 'out_of_memory' if self.backend.is_out_of_memory(exc) else 'execution_error'
                for r in chunk:
                    self.genlog.write(json.dumps(dict(meta, request_id=r['id'], **{k: r[k] for k in REQUEST_KEYS},
                                                      prediction=None, status=failed, error=repr(exc)[:500]),
                                                 ensure_ascii=False) + '\n')
                degrade = failed == 'out_of_memory' and len(chunk) > gen['fallback_batch_size']
                if not degrade:
                    raise
            if degrade:
                # Registered degradation, not a retry of an unchanged call: smaller batches from here on.
                self.backend.release_memory()
                self.batch_size = gen['fallback_batch_size']
                self.receipt['generation'].update(batch_size=self.batch_size, out_of_memory_fallback=True)
                queue = [call[i:i + self.batch_size] for i in range(0, len(call), self.batch_size)] + queue
                continue
            seconds = self.clock() - began
            self.usage['generation_sequences_completed'] += len(chunk)
            if answers[0]['batch_steps'] >= gen['min_steps_for_timing']:   # short calls are dominated by the prompt pass
                self.step_seconds.append(seconds / answers[0]['batch_steps'])
                self.receipt['generation']['step_seconds_max'] = max(self.step_seconds)
            for r, a in zip(chunk, answers):
                self.usage['generated_tokens'] += a['output_tokens']
                row = dict(meta, request_id=r['id'], **{k: r[k] for k in REQUEST_KEYS}, batch_seconds=seconds, **a)
                self.genlog.write(json.dumps(row, ensure_ascii=False) + '\n')
                rows.append(row)
            self.persist()
        return rows

    # ------------------------------------------------------------------ phases
    def preflight(self):
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        source = self.plan['source']
        for info in self.plan['v3_adapters'].values():
            path = Path(source['v3_adapter_dir']) / info['file']
            if not path.is_file() or path.stat().st_size != info['bytes']:
                raise RuntimeError('adapter file missing or of the wrong size: ' + info['file'])
        if self.tokenizer_factory is None:
            tok = v3('backend').TokenizerOnly.from_config(self.plan['backend_config'])
        else:
            tok = self.tokenizer_factory(self.plan['backend_config'])
        r2 = [len(tok.encode(r['prompt'], 'R2')) for r in self.plan['requests']]
        r0 = [len(tok.encode(r['prompt'], 'R0')) for r in self.plan['score_requests']]
        if max(r2 + r0) > self.plan['caps']['max_input_tokens']:
            raise RuntimeError('a prompt exceeds the registered input limit')
        self.receipt['prompt_tokens'] = dict(r2_min=min(r2), r2_max=max(r2), r0_min=min(r0), r0_max=max(r0))

    def load_backend(self):
        if self.backend_factory is None:
            from ..revision_dose_readout_v1.rd_backend import RDBackend
            self.backend = RDBackend.from_config(self.plan['backend_config'])
        else:
            self.backend = self.backend_factory(self.plan['backend_config'])
        self.receipt['hardware'] = self.backend.hardware()
        self.receipt['status'] = 'running'

    def rehearsal(self):
        """Not data.  Fails fast if scoring or generation is broken; records the padding measurement (never a gate)."""
        b, gen = self.backend, self.plan['generation']
        b.reset_adapter(0)
        batch = [self.by_id[i] for i in self.plan['batches'][0]['request_ids']]
        ids = [b.encode(r['prompt'], 'R2') for r in batch]
        finite = lambda x: x if math.isfinite(x) else None
        try:
            probe = [{k: (finite(v) if isinstance(v, float) else v) for k, v in row.items()}
                     for row in b.padding_probe(ids)]
            complete = all(row['left_max_abs'] is not None and row['right_max_abs'] is not None for row in probe)
            noise = max((row['right_max_abs'] for row in probe if row['right_max_abs'] is not None), default=None)
            leak = max((row['left_max_abs'] for row in probe if row['left_max_abs'] is not None), default=None)
            limit = None if noise is None else max(gen['padding_floor'], gen['padding_noise_factor'] * noise)
            decision = dict(left_max_abs=leak, right_max_abs=noise, limit=limit, all_finite=complete,
                            within_noise=bool(leak <= limit) if complete else None,
                            pad_tokens_max=max(row['pad'] for row in probe), gates_the_run=False)
        except StopBudget:                       # a termination signal is not a failed measurement (sixth review)
            raise
        except Exception as exc:                 # the measurement is a record, not a condition of the run
            probe, decision = None, dict(error=repr(exc)[:500], within_noise=None, gates_the_run=False)
        self.receipt['generation']['padding'] = decision
        first = self.plan['score_requests'][0]
        score_ids = b.encode(first['prompt'], 'R0')
        self.check(inputs=len(score_ids), scoring=1)
        self.usage['scoring_sequences_attempted'] += 1
        scored = b.score_audit(score_ids, self.plan['r0']['top_k'])
        self.usage['scoring_sequences_completed'] += 1
        new = gen['rehearsal_new_tokens']
        self.check(inputs=sum(map(len, ids)), generations=len(ids), outputs=len(ids) * new)
        self.usage['generation_sequences_attempted'] += len(ids)
        together = b.generate_many(ids, max_new_tokens=new)
        self.usage['generation_sequences_completed'] += len(ids)
        self.usage['generated_tokens'] += sum(g['output_tokens'] for g in together)
        if len(together) != len(ids) or any(not 1 <= g['output_tokens'] <= new for g in together):
            raise RuntimeError('rehearsal generation malformed')
        self.write(self.out / 'rehearsal.json', dict(
            padding_rows=probe, padding_decision=decision, request_ids=[r['id'] for r in batch],
            generation_in_batch=together, score_request_id=first['id'], score=scored,
            word_ids=dict(false=b.false_id, true=b.true_id)))

    def gpu_peak_bytes(self):
        try:
            torch = self.backend.torch
            return int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
        except Exception:
            return None

    def terminal_tags(self):
        """The 12 v3 terminal adapters in the order of the plan's stage-1 batches."""
        tags = []
        for batch in self.plan['batches']:
            if batch['stage'] == 'stage1' and batch['tag'] not in tags:
                tags.append(batch['tag'])
        return tags

    def score(self):
        """One-token score.  A failure stops the job: nothing is retried."""
        b, source = self.backend, self.plan['source']
        states = [(tag, 'terminal', None, self.plan['v3_adapters'][tag], Path(source['v3_adapter_dir']))
                  for tag in self.terminal_tags()]
        for tag, state, step, info, folder in states:
            b.load_adapter(folder / info['file'], fingerprint=info['fingerprint'], sha256=info['sha256'])
            for r in self.plan['score_requests']:
                ids = b.encode(r['prompt'], 'R0')
                self.check(inputs=len(ids), scoring=1)
                self.usage['scoring_sequences_attempted'] += 1
                began = self.clock()
                base = dict(run_id=tag, state=state, step=step, readout='R0', request_id=r['id'],
                            **{k: r[k] for k in SCORE_KEYS})
                try:
                    answer = b.score_audit(ids, self.plan['r0']['top_k'])
                except BaseException as exc:
                    self.scores.write(json.dumps(dict(base, prediction=None, status='execution_error', error=repr(exc)[:500]),
                                                 ensure_ascii=False) + '\n')
                    raise
                self.usage['scoring_sequences_completed'] += 1
                self.scores.write(json.dumps(dict(base, status='ok', seconds=self.clock() - began, **answer),
                                             ensure_ascii=False, allow_nan=False) + '\n')
            self.receipt['scored'].append(f'{tag}:{state}')
            self.persist()

    def judge_stage1(self, tag, rule):
        """README 4.2: decided on the spot, from this adapter's own complete stage-1 outputs, with the same
        function the analysis uses."""
        order = [r['id'] for r in self.plan['requests'] if r['rule'] == rule and r['condition'] == 'noop']
        by = {row['request_id']: row for row in self.stage_rows[('stage1', tag)]}
        if sorted(by) != sorted(order):
            raise RuntimeError('stage 1 of %s is not exactly one row per item' % tag)
        short = sum(by[i]['output_tokens'] < self.plan['generation']['short_answer_tokens'] for i in order)
        limit = R.frac(self.plan['reading']['stage1']['short_share_below'])
        record = dict(noop=[by[i]['prediction'] if by[i]['status'] == 'ok' else None for i in order],
                      thinks=R.F(short, len(order)) < limit)
        gate = R.stage1(self.plan, rule, record)
        self.receipt['stage1'][tag] = dict(
            passed=gate['passed'], label=gate['label'], thinks=gate['thinks'], short_outputs=short, items=len(order),
            valid=str(gate['valid']), discriminating_right=str(gate['discriminating_right']),
            discriminating_other_clause=str(gate['discriminating_other_clause']))
        return gate['passed']

    def main_phase(self):
        b, folder = self.backend, Path(self.plan['source']['v3_adapter_dir'])
        last_stage1 = {batch['tag']: batch['id'] for batch in self.plan['batches'] if batch['stage'] == 'stage1'}
        stopped, loaded = None, None
        for batch in self.plan['batches']:
            bid, tag, stage = batch['id'], batch['tag'], batch['stage']
            reason = None
            if stopped:
                reason = 'not_run_' + stopped
            elif stage in ('stage2', 'repeat'):
                verdict = self.receipt['stage1'].get(tag)
                if verdict is None:
                    raise RuntimeError('no stage-1 verdict for %s before its %s' % (tag, stage))
                if not verdict['passed']:
                    reason = 'not_run_stage1_not_passed'
            if reason is None and not self.forecast_fits(-(-len(batch['request_ids']) // self.batch_size)):
                stopped = 'budget'
                self.receipt['generation'].update(stopped=stopped, stopped_at=bid)
                reason = 'not_run_budget'
            if reason:
                self.receipt['batches'][bid] = dict(status=reason, stage=stage, tag=tag, rows=0)
                continue
            began = self.clock()
            if tag != loaded:
                if tag == 'base':
                    b.reset_adapter(0)
                else:
                    info = self.plan['v3_adapters'][tag]
                    b.load_adapter(folder / info['file'], fingerprint=info['fingerprint'], sha256=info['sha256'])
                loaded = tag
            ready = self.clock()
            rows = self.generate(batch['request_ids'], batch, tag)
            self.stage_rows.setdefault((stage, tag), []).extend(rows)
            self.receipt['batches'][bid] = dict(
                status='complete', stage=stage, tag=tag, rows=len(rows), load_seconds=ready - began,
                generation_seconds=self.clock() - ready, finished_elapsed=self.elapsed(),
                gpu_peak_bytes=self.gpu_peak_bytes())
            if stage == 'stage1' and bid == last_stage1[tag]:
                self.judge_stage1(tag, batch['rule'])
            self.persist()

    def execute(self):
        self.preflight()
        self.phase('model_loading')
        self.check()
        self.load_backend()
        for name, fn in [('rehearsal', self.rehearsal), ('score', self.score), ('main', self.main_phase)]:
            self.phase(name)
            fn()
            self.receipt['phases'][name]['finished_elapsed'] = self.elapsed()
        # a budget stop between batches is a registered outcome: what did not run is recorded batch by batch
        self.receipt['status'] = 'complete_partial' if self.receipt['generation']['stopped'] else 'complete'

    def close(self):
        for log in (self.genlog, self.scores):
            log.flush()
            os.fsync(log.fileno())
            log.close()
        self.receipt['phase'] = 'terminal'
        try:
            self.persist()
        finally:
            if hasattr(self, 'backend'):
                self.backend.close()


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    a.packet, a.out = a.packet.resolve(), a.out.resolve()
    if a.packet != HERE.parents[2]:
        raise SystemExit("Set --packet to the release notice folder.")
    a.out.mkdir(parents=True, exist_ok=False)
    session = Session(a.packet, a.out, start)

    def terminate(signum, _frame):
        raise StopBudget(f'process signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    try:
        session.execute()
    except BaseException as exc:
        session.receipt['status'] = 'budget_stopped' if isinstance(exc, StopBudget) else 'failed'
        session.receipt['error'] = repr(exc)
        (a.out / 'traceback.txt').write_text(traceback.format_exc())
        raise
    finally:
        session.close()
        print(session.receipt['status'], flush=True)


if __name__ == '__main__':
    main()
