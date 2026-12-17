"""Formal observation policy, ABC3 orchestration and unchanged CPU I/O lifecycle."""
import base64,gzip,io,json,os,subprocess,sys,tarfile
from types import SimpleNamespace
import pytest


def test_disabled_diagnostics_do_not_read_clock_or_grow_records(monkeypatch):
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import diagnostics
    monkeypatch.setenv('EC_SSD_OBSERVATION','summary')
    diag=diagnostics.Diagnostics()
    with monkeypatch.context() as patch:
        patch.setattr(diagnostics.time,'monotonic_ns',lambda:pytest.fail('disabled diagnostics read clock'))
        diag.event_ids('r','a','queued')
        diag.event(SimpleNamespace(output=SimpleNamespace(shape=(2,2),dtype='x',nbytes=16),request_id='r',identifier='a'),'done')
        diag.duration('poll',10)
        assert diag.snapshot()['records']==[]
    assert not diag.enabled and not diag._rows and not diag._timers


def test_summary_frontend_keeps_only_mm_and_request_count_in_two_processes(tmp_path):
    from prometheus_client import CollectorRegistry,generate_latest,multiprocess
    from phase_observation import values,frontend_process_counts
    folder=tmp_path/'prom';folder.mkdir()
    env={**os.environ,'EC_SSD_OBSERVATION':'summary','PROMETHEUS_MULTIPROC_DIR':str(folder)}
    script='''import asyncio,logging,json
from concurrent.futures import ThreadPoolExecutor
import frontend_observation as f
# A forbidden per-request log or JSON operation should fail the child.
f.logging.getLogger('vllm.ec_frontend').info=lambda *a,**k:(_ for _ in ()).throw(AssertionError('detailed log enabled'))
async def main():
 with ThreadPoolExecutor(max_workers=1) as pool:
  payload=object()
  async def app(scope,receive,send):
   for name in ('media','template','tokenize','engine_submit'):
    with f.stage(name):f.mark('ignored')
   assert await f.observed_mm_async(lambda x:x,pool)(payload) is payload
  async def unused(*args):raise AssertionError('body touched')
  middleware=f.FrontendTimingMiddleware(app)
  # Prometheus initializes its mmap label keys with JSON once at startup.
  f.json.dumps=lambda *a,**k:(_ for _ in ()).throw(AssertionError('JSON tracing enabled'))
  for i in range(3):await middleware({'type':'http','path':'/v1/chat/completions','headers':[]},unused,unused)
 assert f._TRACE.get() is None
asyncio.run(main())
'''
    children=[subprocess.Popen([sys.executable,'-c',script],env=env) for _ in range(2)]
    try:assert all(p.wait(timeout=30)==0 for p in children)
    finally:
        for p in children:
            if p.poll() is None:p.kill();p.wait()
    registry=CollectorRegistry();multiprocess.MultiProcessCollector(registry,path=str(folder));text=generate_latest(registry).decode();data=values(text)
    assert data['vllm:ec_frontend_mm_queue_seconds_count']==6
    assert data['vllm:ec_frontend_mm_execute_seconds_count']==6
    assert sorted(frontend_process_counts(text).values())==[3,3]
    for name in ['media','template','tokenize','engine_submit']:assert 'vllm:ec_frontend_'+name+'_seconds' not in text


@pytest.mark.parametrize('missing',[False,True])
def test_summary_mode_preserves_memfd_cpu_get_copy_ack(monkeypatch,missing):
    monkeypatch.setenv('EC_SSD_OBSERVATION','summary')
    from tests.v1.ec_connector.unit.test_memfd_prefetch import make_pool,wait,SPEC,MemoryStore,MooncakeEmbeddingStoreClient,MemfdWorkerLoader,StoreLoadSpec,torch
    pool,native,tensor=make_pool();client=MooncakeEmbeddingStoreClient(MemoryStore(),read_buffer_bytes=160);loader=MemfdWorkerLoader(client,'test')
    identifier='missing' if missing else 'a';spec=StoreLoadSpec(identifier,SPEC,0,'R')
    try:
        pool.add('R',{identifier:SPEC});wait(lambda:pool.stats()['active_reads']==0)
        assert pool.ready('L',spec)
        loads=pool.dispatch({'L':spec});assert loads['L'].timeline=={}
        loader.submit_memfd(loads,pool.descriptor,'cpu',pool.stats());cache={}
        results,copied=loader.progress(cache,'cpu',lambda *a:None)
        if missing:assert results=={'L':False} and not copied and not cache
        else:assert copied=={'L'} and torch.equal(cache['a'],tensor)
        pool.complete(results,copied);assert pool.stats()['leased_items']==0
        assert pool._diagnostics.snapshot()['records']==loader._diagnostics.snapshot()['records']==[]
    finally:loader.shutdown();pool.close();client.close()
    assert not native.registered


def test_summary_worker_installs_no_gpu_observation_but_counts_encoding(monkeypatch):
    from tests.v1.ec_connector.integration.ssd_test_worker import SSDTestWorkerExtension
    from vllm.distributed.ec_transfer import ec_transfer_state
    monkeypatch.setenv('EC_SSD_OBSERVATION','summary')
    inputs=[object(),object()];outputs=[object(),object()]
    prepare=lambda *_:None
    runner=SimpleNamespace(device='cpu',prepare_mm_inputs=prepare,execute_mm_encoder=lambda x:outputs,cudagraph_manager=SimpleNamespace(),encoder_cache=SimpleNamespace(encoder_outputs={}))
    worker=SimpleNamespace(_output_store=None,_store_loader=None)
    monkeypatch.setattr(ec_transfer_state,'get_ec_transfer',lambda:SimpleNamespace(_worker=worker))
    extension=SSDTestWorkerExtension();extension.model_runner=SimpleNamespace(model_state=SimpleNamespace(encoder_runner=runner))
    assert extension.ssd_test_arm()
    assert runner.prepare_mm_inputs is prepare
    assert not hasattr(runner,'_ec_gpu_observation') and not hasattr(runner.cudagraph_manager,'_ec_gpu_observation')
    assert runner.execute_mm_encoder(inputs) is outputs
    state=extension.ssd_test_state();assert state['encoded_items']==2 and state['encoder_gpu']['enabled'] is False


def test_phase_observer_scrapes_only_at_boundaries(tmp_path,monkeypatch):
    import phase_observation as phase
    seen=[]
    class Session:
        trust_env=True
        def get(self,url,timeout):
            seen.append(url)
            return SimpleNamespace(text='vllm:request_queue_time_seconds_count 0\n',raise_for_status=lambda:None)
        def close(self):pass
    monkeypatch.setattr(phase.requests,'Session',Session)
    services=[('E0',SimpleNamespace(url_for=lambda x:'http://E0/'+x)),('PD0',SimpleNamespace(url_for=lambda x:'http://PD0/'+x))]
    with phase.observe_phase(services,'replay-3',tmp_path):
        assert len(seen)==2
    assert len(seen)==4
    saved=json.loads((tmp_path/'replay-3.queues.json').read_text());assert not saved['samples'] and saved['periodic_sampling_enabled'] is False


@pytest.mark.parametrize('failure',[None,'B','C'])
def test_actual_abc_launcher_preserves_groups_and_stops_after_failure(tmp_path,failure):
    from ac_runs import run_abc
    script='''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('group','model','gpus','ssd-mount','prefetch-workers','topology'):p.add_argument('--'+name)
a=p.parse_args();root=Path(__file__).parent
assert a.topology=='2e3pd-tp2' and len(a.gpus.split(','))==8
(root/'seen.json').write_text(json.dumps(vars(a)))
raise SystemExit(9 if a.group==a.model else 0)
'''
    (tmp_path/'run.py').write_text(script);(tmp_path/'FILES.json').write_text(json.dumps({'run.py':'unused'}))
    for name in ['source','dataset']:(tmp_path/name).mkdir()
    rc=run_abc(tmp_path,sys.executable,{**os.environ,'EC_SSD_TOPOLOGY':'2e3pd-tp2'},failure or 'ok','0,1,2,3,4,5,6,7',str(tmp_path),4)
    result=next(tmp_path.glob('abc-*'));status=json.loads((result/'abc-status.json').read_text())
    expected=['A','B'] if failure=='B' else ['A','B','C']
    assert list(status['exit_codes'])==expected and status['groups_requested']==['A','B','C']
    assert status['complete']==(failure is None) and rc==(1 if failure else 0)
    for group in expected:assert json.loads((result/group/'seen.json').read_text())['group']==group


def test_abc_three_round_analysis_and_extraction_preserve_b_and_replay3(tmp_path):
    from ANALYZE import analyze
    from EXTRACT import extract
    root=tmp_path/'abc-1';root.mkdir();(root/'abc-status.json').write_text(json.dumps({'groups_requested':['A','B','C'],'exit_codes':dict.fromkeys('ABC',0),'complete':True}))
    for group in 'ABC':
        result=root/group/'gpu-results'/(group+'-1');result.mkdir(parents=True)
        (result/'summary.json').write_text(json.dumps({'baseline':{'replay_count':3},'model':'same','gpus':list('01234567'),'dataset':{'images':1}}))
        for phase in ['warmup','population','replay-1','replay-2','replay-3']:
            bench={'requests':16 if phase=='warmup' else 1050,'elapsed_s':10 if phase.startswith('replay') else 999,'mean_ttft_s':1,'mean_e2e_s':2}
            (result/(phase+'.summary.json')).write_text(json.dumps(bench))
            state={'encoder_gpu':{'enabled':False},'prefetch_diagnostics':{'enabled':False}}
            (result/(phase+'.evidence.json')).write_text(json.dumps({'before':[state],'after':[state]}))
            (result/(phase+'.queues.json')).write_text(json.dumps({'timing_deltas':{},'samples':[],'errors':[]}))
    report=analyze(root);assert set(report['groups'])==set('ABC')
    assert report['groups']['B']['combined_replays']['requests']==3150
    assert report['groups']['C']['combined_replays']['requests_per_s']==105
    assert report['groups']['A']['phases']['replay-3']['gpu_encode']['enabled'] is False
    assert report['groups']['C']['recovery']['enabled'] is False
    assert all(key in report for key in ['B_vs_A_percent','C_vs_A_percent','C_vs_B_percent'])
    out=extract(root.parent,root)
    with tarfile.open(fileobj=io.BytesIO(base64.b85decode(out.read_bytes())),mode='r:gz') as archive:
        names=archive.getnames();assert 'abc-performance.json.gz' in names
        assert any(name.startswith('B/') and 'replay-3' in name for name in names)
        assert json.loads(gzip.decompress(archive.extractfile('SOURCE.json.gz').read()))['groups']==list('ABC')
