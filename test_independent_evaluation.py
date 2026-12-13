"""Offline only: any unmocked HTTP session fails immediately."""
import asyncio
from contextlib import ExitStack, closing
import copy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import checkpoint
import evaluate
import experiment_paths
import independent_evaluation as ie
import independent_suite as suite
import inference
import llm_provider
import reliability
import request_journal


class IndependentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.real_root=experiment_paths.ROOT
        self.datasets={d:inference.prepare_dataset(d,'expert') for d in ('ASAP2','JP_GLOBAL1')}
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.addCleanup(self.temp.cleanup)
        self.stack.enter_context(patch.object(experiment_paths,'ROOT',self.root))
        self.stack.enter_context(patch.object(inference,'prepare_dataset',side_effect=lambda d,s:copy.deepcopy(self.datasets[d])))
        # Source optimization fixtures do not depend on private historical experiment outputs.
        self.best_rubrics={d:'Fixture final rubric for '+d for d in self.datasets}
        groups=[]
        for group in suite.GROUPS:
            rubric=self.datasets[group[0]][1] if group[1]=='initial' else self.best_rubrics[group[0]]
            groups.append((*group[:5],ie.digest(rubric)))
        self.stack.enter_context(patch.object(suite,'GROUPS',tuple(groups)))
        for module in (inference,evaluate):
            self.stack.enter_context(patch.object(module,'ASYNC_BATCH_SIZE',4))
            self.stack.enter_context(patch.object(module,'ASYNC_CONCURRENCY',1))
        self.stack.enter_context(patch.dict(os.environ,dict(SUB2API_BASE_URL='http://127.0.0.1:8080/v1',
            SUB2API_PROFILE='codex_oauth',SUB2API_HTTP_RETRIES='0',SUB2API_API_KEY='offline-fixture-only')))
        class Session:
            def __init__(self,**kwargs):self.connector=kwargs.get('connector')
            async def close(self):
                if self.connector:await self.connector.close()
            def post(self,*args,**kwargs):raise AssertionError('Real HTTP forbidden')
            def request(self,*args,**kwargs):raise AssertionError('Real HTTP forbidden')
        self.stack.enter_context(patch('aiohttp.ClientSession',Session))
        self.success=[];self.calls=0;self.fail_after=None;self.failed=False;self.invalid=False
        async def response(messages,model,config,*args,**kwargs):
            self.calls+=1
            position=request_journal.current_scope()
            self.assertEqual(position['stage'],'evaluation')
            if self.fail_after is not None and len(self.success)==self.fail_after and not self.failed:
                self.failed=True
                request_journal.note_transport(dict(http_status=429,outcome='Sub2API HTTP 429'))
                raise llm_provider.ProviderError('Sub2API HTTP 429')
            identity=(position['run_id'],position['essay_id'],position['format_attempt'])
            self.assertNotIn(identity,self.success,'Completed logical request hit HTTP twice')
            self.success.append(identity)
            ds='JP_GLOBAL1' if position['run_id'].startswith('jp-') else 'ASAP2'
            truth={r['essay_id']:r['answer'] for r in self.datasets[ds][4]}
            # Labels and IDs stay local; neither is interpolated into the request.
            self.assertNotIn(position['essay_id'],messages[0]['content'])
            self.assertNotIn('human_score',messages[0]['content'])
            request_journal.note_transport(dict(http_status=200,response_model=model,response_status='completed',
                response_id='fixture-'+ie.digest(str(identity)),usage=dict(input_tokens=10,
                input_tokens_details=dict(cached_tokens=4),output_tokens=2)))
            return 'Rationale: fixture\nRating: '+str(9 if self.invalid else truth[position['essay_id']])
        self.stack.enter_context(patch.object(llm_provider,'get_response_async',side_effect=response))
        for group in suite.GROUPS:
            args=suite.arguments(group);source=experiment_paths.source_optimization(args)
            if source.exists():continue
            source.mkdir(parents=True)
            baseline=self.datasets[group[0]][1]
            best=self.best_rubrics[group[0]]
            (source/'round_000').mkdir();(source/'round_000/initial_rubric.txt').write_text(baseline,encoding='utf-8')
            (source/'best_rubric.txt').write_text(best,encoding='utf-8')
            cfg=reliability.run_config(args)
            cfg['arguments']=dict(cfg['arguments'],optimize_method='base',with_rationale=True)
            if args.dataset=='ASAP2':cfg['runtime']['endpoint']=ie.ENDPOINT_CHANGE[0]
            ie.save(source/'run_config.json',cfg)
            ie.save(source/'checkpoint.json',dict(next_round=6,best_rubric=best))

    def config(self,index=0):
        args=suite.arguments(suite.GROUPS[index]);return args,ie.plan(args)

    async def test_english_complete_metrics_and_artifacts(self):
        args,plan=self.config()
        result=await evaluate.main(args)
        self.assertEqual((result['valid_n'],result['invalid_n'],result['qwk'],result['mae'],result['accuracy'],result['mean_signed_error']),(302,0,1.,0.,1.,0.))
        self.assertEqual(len(result['confusion_matrix']),6)
        target=experiment_paths.output_path(args,'evaluation')
        self.assertTrue(ie.completed(target,plan[0],plan[3]))
        self.assertEqual(ie.load(target/'completion.json')['files_sha256']['run_config.json'],
                         hashlib.sha256((target/'run_config.json').read_bytes()).hexdigest())
        self.assertEqual(len((target/'scoring.jsonl').read_text().splitlines()),302)

    async def test_japanese_complete_and_range(self):
        args,_=self.config(2);result=await evaluate.main(args)
        self.assertEqual((result['valid_n'],len(result['confusion_matrix'])),(228,5))
        self.assertEqual(reliability.parse_venus_score('Rating: 6',(1,6)),(6,'ok'))
        self.assertEqual(reliability.parse_venus_score('Rating: 6',(1,5))[1],'out_of_range')

    async def test_resume_equals_continuous_without_duplicate_statistics(self):
        args,_=self.config();self.fail_after=4
        with self.assertRaises(llm_provider.ProviderError):await evaluate.main(args)
        self.assertEqual(len(self.success),4)
        args.resume=True;resumed=await evaluate.main(args)
        self.assertEqual(len(self.success),302)
        target=experiment_paths.output_path(args,'evaluation')
        self.assertEqual(len((target/'scoring.jsonl').read_text().splitlines()),302)
        self.assertEqual(len((target/'results.jsonl').read_text().splitlines()),302)
        with closing(sqlite3.connect(target/'requests.sqlite3')) as db:
            self.assertEqual(db.execute('select count(*) from attempts').fetchone()[0],303)
        # A different run with the same fixed responses must have identical metrics.
        args2=copy.copy(args);args2.run_id='asap2-venus-initial-sub2api-20261214-02';args2.resume=False
        continuous=await evaluate.main(args2)
        self.assertEqual(resumed,continuous)

    async def test_suite_resume_skips_completed_groups_and_stops_at_current_failure(self):
        self.fail_after=306
        with self.assertRaises(llm_provider.ProviderError):await suite.run()
        state=ie.load(suite.control()/'status.json');self.assertEqual((state['status'],state['group']),('stopped',2))
        third=experiment_paths.output_path(suite.arguments(suite.GROUPS[2]),'evaluation')
        self.assertFalse(third.exists())
        await suite.run(True)
        self.assertEqual((len(self.success),self.calls),(1060,1061))
        await suite.run(True)
        self.assertEqual(self.calls,1061)
        snap=suite.snapshot();self.assertEqual((snap['status'],snap['valid_n'],snap['percent']),('completed',1060,100.))

    def test_endpoint_change_is_recorded(self):
        _,plan=self.config();record=plan[0]['deployment_comparison']
        self.assertTrue(record['endpoint_changed']);self.assertEqual(record['historical_endpoint'],ie.ENDPOINT_CHANGE[0])
        self.assertEqual(record['current_endpoint'],ie.ENDPOINT_CHANGE[1])

    def test_unapproved_endpoint_rejected(self):
        args,_=self.config();p=experiment_paths.source_optimization(args)/'run_config.json';d=ie.load(p)
        d['runtime']['endpoint']='http://unexpected.invalid/v1/responses';ie.save(p,d)
        with self.assertRaisesRegex(ValueError,'Endpoint'):ie.plan(args)

    def test_other_runtime_change_rejected(self):
        args,_=self.config();p=experiment_paths.source_optimization(args)/'run_config.json';d=ie.load(p)
        d['runtime']['http_retries']=1;ie.save(p,d)
        with self.assertRaisesRegex(ValueError,'runtime'):ie.plan(args)

    def test_source_rubric_mismatch_rejected(self):
        args,_=self.config(1);p=experiment_paths.source_optimization(args)/'best_rubric.txt';p.write_text('changed',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'rubric'):ie.plan(args)

    def test_initial_rubric_mismatch_rejected(self):
        args,_=self.config();p=experiment_paths.source_optimization(args)/'round_000/initial_rubric.txt';p.write_text('changed',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Initial rubric'):ie.plan(args)

    def test_split_mismatch_rejected(self):
        args,_=self.config();p=experiment_paths.source_optimization(args)/'run_config.json';d=ie.load(p)
        d['split_sha256']='changed';ie.save(p,d)
        with self.assertRaisesRegex(ValueError,'split_sha256'):ie.plan(args)

    async def test_qwk_file_alone_is_not_completion(self):
        args,plan=self.config();p=experiment_paths.output_path(args,'evaluation');p.mkdir(parents=True);(p/'qwk.txt').write_text('1')
        self.assertFalse(ie.completed(p,plan[0],plan[3]))

    async def test_invalid_scores_do_not_advance_suite(self):
        self.invalid=True
        with patch('builtins.print'),self.assertRaisesRegex(ValueError,'invalid scores'):await suite.run()
        state=ie.load(suite.control()/'status.json');self.assertEqual(state['group'],1)
        p=experiment_paths.output_path(suite.arguments(suite.GROUPS[0]),'evaluation')
        self.assertFalse((p/'completion.json').exists())

    async def test_resume_rejects_changed_code_fingerprint(self):
        args,_=self.config();self.fail_after=4
        with self.assertRaises(llm_provider.ProviderError):await evaluate.main(args)
        path=experiment_paths.output_path(args,'evaluation')/'run_config.json';d=ie.load(path);d['code_sha256']['evaluate.py']='changed';ie.save(path,d)
        args.resume=True;before=self.calls
        with self.assertRaisesRegex(ValueError,'configuration mismatch'):await evaluate.main(args)
        self.assertEqual(self.calls,before)

    def test_exclusive_lock_rejects_duplicate_writer(self):
        with checkpoint.exclusive_writer(self.root):
            with self.assertRaises(OSError):
                with checkpoint.exclusive_writer(self.root):pass

    def test_signed_error_and_confusion_orientation(self):
        result=ie.metrics(['Rating: 3','Rating: 2'],[dict(answer=2),dict(answer=4)],(1,6))
        self.assertEqual(result['mean_signed_error'],-.5)
        self.assertEqual(result['mae'],1.5)
        self.assertEqual(result['confusion_matrix'][1][2],1)
        self.assertEqual(result['confusion_matrix'][3][1],1)


if __name__=='__main__':unittest.main()
