"""CPU checks for multi-API isolation and actual multiprocess metrics."""
from pathlib import Path
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[5]


def test_upstream_cache_factory_uses_processor_only_for_two_api_processes():
    from vllm.multimodal.cache.factories import _get_cache_type
    mm = SimpleNamespace(mm_processor_cache_gb=.3, mm_processor_cache_type='lru')
    model = SimpleNamespace(supports_multimodal_inputs=True, get_multimodal_config=lambda: mm)
    parallel = SimpleNamespace(_api_process_count=1, data_parallel_size=1, data_parallel_external_lb=False)
    config = SimpleNamespace(model_config=model, parallel_config=parallel)
    assert _get_cache_type(config) == 'lru'
    parallel._api_process_count = 2
    assert _get_cache_type(config) == 'processor_only'
    mm.mm_processor_cache_gb = 0
    assert _get_cache_type(config) is None


def test_two_spawned_processes_preserve_and_aggregate_all_frontend_metrics(tmp_path):
    from prometheus_client import CollectorRegistry, generate_latest, multiprocess
    from phase_observation import frontend_process_counts, values
    # Each subprocess imports prometheus after env setup, matching vLLM spawn.
    folder = tmp_path/'prom';folder.mkdir()
    env = {**os.environ, 'PROMETHEUS_MULTIPROC_DIR': str(folder)}
    script = '''import asyncio,os,sys,time
from pathlib import Path
import frontend_observation as f
async def app(scope,receive,send):
 for stage in f.STAGES:
  with f.stage(stage):pass
async def unused(*args):raise AssertionError('body touched')
async def main():
 m=f.FrontendTimingMiddleware(app)
 for i in range(int(sys.argv[1])):
  await m({'type':'http','path':'/v1/chat/completions','headers':[]},unused,unused)
 Path(sys.argv[2]).write_text(str(os.getpid()))
asyncio.run(main())
'''
    children=[subprocess.Popen([sys.executable,'-c',script,str(n),str(tmp_path/f'pid{i}')],env=env) for i,n in enumerate([3,5])]
    try:
        assert all(child.wait(timeout=30)==0 for child in children)
    finally:
        for child in children:
            if child.poll() is None:child.kill();child.wait()
    registry=CollectorRegistry();multiprocess.MultiProcessCollector(registry,path=str(folder))
    text=generate_latest(registry).decode();counts=frontend_process_counts(text)
    assert sorted(counts.values())==[3,5]
    assert set(counts)=={(tmp_path/f'pid{i}').read_text() for i in range(2)}
    data=values(text)
    for stage in ['media','template','tokenize','mm_queue','mm_execute','engine_submit']:
        assert data['vllm:ec_frontend_'+stage+'_seconds_count']==8


def test_two_cpu_processors_produce_identical_tokens_grids_and_tensor_bytes(tmp_path):
    dataset = ROOT/'dataset'
    # Small real images limit CPU memory while exercising the actual processor.
    rows=[json.loads(line) for line in (dataset/'measurement.jsonl').read_text().splitlines()]
    image=min((im['path'] for r in rows for im in r['images']),key=lambda p:(dataset/p).stat().st_size)
    script='''from pathlib import Path
import hashlib,json,sys
import numpy as np
from PIL import Image,ImageOps
from transformers import AutoProcessor
p=AutoProcessor.from_pretrained(sys.argv[1],local_files_only=True)
with Image.open(sys.argv[2]) as im:
 im=ImageOps.exif_transpose(im).convert('RGB')
 out=p(images=[im],text=p.image_token,return_tensors='np')
record={k:{'shape':list(np.asarray(v).shape),'dtype':str(np.asarray(v).dtype),'sha256':hashlib.sha256(np.asarray(v).tobytes()).hexdigest()} for k,v in out.items()}
Path(sys.argv[3]).write_text(json.dumps(record,sort_keys=True))
'''
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'}
    children=[subprocess.Popen([sys.executable,'-c',script,str(ROOT/'model-metadata'),str(dataset/image),str(tmp_path/f'out{i}.json')],env=env) for i in range(2)]
    try:
        assert all(child.wait(timeout=90)==0 for child in children)
    finally:
        for child in children:
            if child.poll() is None:child.kill();child.wait()
    assert (tmp_path/'out0.json').read_text()==(tmp_path/'out1.json').read_text()
    assert 'pixel_values' in json.loads((tmp_path/'out0.json').read_text())


def test_service_does_not_inherit_another_services_prometheus_directory(monkeypatch,tmp_path):
    from contextlib import contextmanager
    import services
    from experiment import server_arguments
    captured={}
    @contextmanager
    def fake(command,**kwargs):
        captured.update(kwargs);yield object()
    monkeypatch.setattr(services,'launch_logged_service',fake)
    monkeypatch.setenv('PROMETHEUS_MULTIPROC_DIR','/bad-shared-metrics')
    with services.start_vllm_server('/offline/model',server_arguments('cpu',True,19019,'C'),env_dict={},label='E0',log_path=tmp_path/'E0.log',timeout=1):pass
    assert 'PROMETHEUS_MULTIPROC_DIR' not in captured['env']
    assert captured['env']['MC_TE_FILTERS']=='mlx5_6'


def test_six_gpu_layout_and_routing_do_not_use_occupied_cards():
    from experiment import BASELINE, select_topology, service_layout, route_pair
    old=BASELINE.copy()
    try:
        select_topology('2e2pd-tp2')
        assert BASELINE['default_gpus']=='0,1,2,3,4,5'
        assert service_layout(list('012345'))==[(False,0,'2,3'),(False,1,'4,5'),(True,0,'0'),(True,1,'1')]
        assert BASELINE['pd_count']==2
        for i in range(1050):
            encoder,pd=route_pair({'source_idx':i,'measurement_encoder':i%2},i,'measurement')
            assert encoder==i%2 and pd==i%2
        with pytest.raises(AssertionError):service_layout(list('01234567'))
        with pytest.raises(AssertionError):service_layout(list('012344'))
    finally:
        BASELINE.clear();BASELINE.update(old)


def test_six_gpu_cli_propagates_topology_and_default_devices_before_prepare(monkeypatch):
    import run
    class Prepared(Exception):pass
    def prepare():
        assert os.environ['EC_SSD_TOPOLOGY']=='2e2pd-tp2'
        assert os.environ['SSD_E2E_GPUS']=='0,1,2,3,4,5'
        raise Prepared
    defaults={'EC_SSD_TOPOLOGY':'2e3pd-tp2','SSD_E2E_GPUS':'0,1,2,3,4,5,6,7','EC_STORE_PREFETCH_WORKERS':'4','MODEL':'/offline/model','SSD_MOUNT':'/nas'}
    for key,value in defaults.items():
        monkeypatch.setenv(key,os.environ.get(key,value))
    monkeypatch.setattr(run,'prepare',prepare)
    monkeypatch.setattr(sys,'argv',['run.py','--topology','2e2pd-tp2'])
    with pytest.raises(Prepared):run.main()
