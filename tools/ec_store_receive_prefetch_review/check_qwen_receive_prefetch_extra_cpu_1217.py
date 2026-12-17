from pathlib import Path
import os,sys,subprocess
r=Path('/delivery/ec-ssd-qwen36-receive-prefetch-1217');python=r/'.venv/bin/python'
if Path(sys.prefix).resolve() != (r/'.venv').resolve():
    if not python.exists():
        subprocess.run(['uv','venv','--offline','--no-python-downloads','--system-site-packages','--python',sys.executable,str(r/'.venv')],check=True)
    os.execve(str(python),[str(python),str(Path(__file__).resolve())],os.environ.copy())
sys.path.insert(0,str(r));import run
python,env=run.prepare();env['VLLM_TARGET_DEVICE']='cpu'
raise SystemExit(subprocess.call([str(python),'-m','pytest','--import-mode=importlib','--noconftest','-c',str(r/'pytest.ini'),'-p','no:cacheprovider','-q',str(r/'test_input_prefetch.py')],env=env))
