from pathlib import Path
import os,sys,subprocess
r=Path('/delivery/ec-ssd-qwen36-receive-prefetch-1217');python=r/'.venv/bin/python'
if Path(sys.prefix).resolve() != (r/'.venv').resolve():
    if not python.exists():
        subprocess.run(['uv','venv','--offline','--no-python-downloads','--system-site-packages','--python',sys.executable,str(r/'.venv')],check=True)
    os.execve(str(python),[str(python),str(Path(__file__).resolve())],os.environ.copy())
sys.path.insert(0,str(r));import run
python,env=run.prepare();env['VLLM_TARGET_DEVICE']='cpu'
subprocess.run([str(python),str(r/'cli_check.py')],env=env,check=True)
paths=[str(r/'test_gpu_processor.py'),str(r/'test_final_acceptance.py'),str(r/'test_background.py'),str(r/'test_input_prefetch.py')]
paths += [str(r/'support/tests/v1/ec_connector/unit'/f) for f in ['test_frontend_observation.py','test_formal_perf.py','test_api2_delivery.py','test_restore_handoff.py','test_memfd_prefetch.py','test_early_miss.py','test_cold_miss_fastpath.py','test_cross_encoder_cache.py','test_worker_ec_connector.py']]
raise SystemExit(subprocess.call([str(python),'-m','pytest','--import-mode=importlib','--noconftest','-c',str(r/'pytest.ini'),'-p','no:cacheprovider','-q',*paths],env=env))
