"""Exercise real owned subprocesses; no model or GPU is started."""

import os
import subprocess
import sys
from contextlib import nullcontext

import psutil
import pytest
from services import launch_logged_service, start_service_group
from vllm.utils.network_utils import get_open_port


def _live(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.parametrize("failure", [False, True])
def test_role_logs_and_cleanup_cover_startup_exit_and_owned_descendants(
    tmp_path, failure
):
    port = get_open_port()
    script = tmp_path / "service.py"
    child_pid = tmp_path / "child.pid"
    script.write_text("""import http.server,subprocess,sys
from pathlib import Path
child=subprocess.Popen([sys.executable,"-c","import time; time.sleep(120)"])
Path(sys.argv[2]).write_text(str(child.pid))
print("worker stdout",flush=True)
print("worker stderr",file=sys.stderr,flush=True)
if sys.argv[3]=="fail":raise SystemExit(7)
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):self.send_response(200);self.end_headers();self.wfile.write(b"ok")
 def log_message(self,*args):pass
try:http.server.HTTPServer(("127.0.0.1",int(sys.argv[1])),Handler).serve_forever()
finally:child.terminate();child.wait()
""")
    sentinel = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True
    )
    log = tmp_path / "PD0-gpu4.log"
    context = launch_logged_service(
        [
            sys.executable,
            str(script),
            str(port),
            str(child_pid),
            "fail" if failure else "ok",
        ],
        env=os.environ.copy(),
        label="A PD0 PodGPU=4",
        log_path=log,
        url=f"http://127.0.0.1:{port}",
        timeout=10,
    )
    try:
        if failure:
            with pytest.raises(RuntimeError, match=r"A PD0 PodGPU=4.*code=7"), context:
                pytest.fail("Failed service must not become ready")
        else:
            with context as service:
                assert service.url_for("health") == f"http://127.0.0.1:{port}/health"
                assert service.process.poll() is None
                assert _live(int(child_pid.read_text()))
            assert service.process.poll() is not None
        assert sentinel.poll() is None, "Cleanup must not kill unrelated processes"
        assert not _live(int(child_pid.read_text()))
        text = log.read_text()
        assert "[A PD0 PodGPU=4] worker stdout" in text
        assert "[A PD0 PodGPU=4] worker stderr" in text
        assert log.with_suffix(".command.json").is_file()
    finally:
        sentinel.terminate()
        sentinel.wait(timeout=5)


def test_role_log_cleanup_runs_on_driver_cancellation(tmp_path):
    port = get_open_port()
    script = tmp_path / "fake_http_service.py"
    script.write_text("""import http.server,sys
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):self.send_response(200);self.end_headers()
 def log_message(self,*args):pass
http.server.HTTPServer(("127.0.0.1",int(sys.argv[1])),Handler).serve_forever()
""")
    with (
        pytest.raises(KeyboardInterrupt),
        launch_logged_service(
            [sys.executable, str(script), str(port)],
            env=os.environ.copy(),
            label="B E0 PodGPU=2",
            log_path=tmp_path / "E0.log",
            url=f"http://127.0.0.1:{port}",
            timeout=10,
        ) as service,
    ):
        raise KeyboardInterrupt
    assert service.process.poll() is not None


def test_sigterm_unwinds_driver_and_stops_owned_service(tmp_path):
    import signal
    import time

    port = get_open_port()
    server = tmp_path / "fake_health_server.py"
    server.write_text("""import http.server,sys
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):self.send_response(200);self.end_headers()
 def log_message(self,*args):pass
http.server.HTTPServer(("127.0.0.1",int(sys.argv[1])),Handler).serve_forever()
""")
    driver = tmp_path / "fake_driver.py"
    ready = tmp_path / "ready.pid"
    driver.write_text("""import os,sys,time
from pathlib import Path
from services import install_shutdown_handlers,launch_logged_service
install_shutdown_handlers()
with launch_logged_service([sys.executable,sys.argv[1],sys.argv[2]],env=os.environ.copy(),label="C PD1 PodGPU=5",log_path=Path(sys.argv[3]).with_suffix(".log"),url="http://127.0.0.1:"+sys.argv[2],timeout=10) as service:
 Path(sys.argv[3]).write_text(str(service.process.pid))
 while True:time.sleep(10)
""")
    process = subprocess.Popen(
        [sys.executable, str(driver), str(server), str(port), str(ready)],
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 15
        while not ready.exists():
            assert process.poll() is None, "Driver exited before health readiness"
            assert time.monotonic() < deadline
            time.sleep(0.05)
        pid = int(ready.read_text())
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=15) != 0
        assert not _live(pid)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        if ready.exists():
            with __import__("contextlib").suppress(ProcessLookupError):
                os.killpg(int(ready.read_text()), signal.SIGKILL)


def _parallel_commands(tmp_path, mode):
    script = tmp_path / "parallel_health.py"
    script.write_text("""import http.server,os,subprocess,sys,time
from pathlib import Path
port,folder,index,mode=sys.argv[1:];folder=Path(folder)
child=subprocess.Popen([sys.executable,"-c","import time;time.sleep(120)"])
(folder/(index+".parent.pid")).write_text(str(os.getpid()))
(folder/(index+".child.pid")).write_text(str(child.pid))
(folder/(index+".started")).touch()
if mode=="failure" and index=="2":
 while len(list(folder.glob("*.started")))<4:time.sleep(0.01)
 raise SystemExit(7)
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):
  ready=len(list(folder.glob("*.started")))==4 and mode not in ("failure","timeout")
  self.send_response(200 if ready else 503);self.end_headers()
 def log_message(self,*args):pass
http.server.HTTPServer(("127.0.0.1",int(port)),Handler).serve_forever()
""")
    ports = set()
    while len(ports) < 4:
        ports.add(get_open_port())
    return [
        [sys.executable, str(script), str(port), str(tmp_path), str(i), mode]
        for i, port in enumerate(sorted(ports))
    ]


@pytest.mark.parametrize("mode", ["normal", "failure", "timeout", "interrupt"])
def test_parallel_group_starts_all_before_ready_and_cleans_up_every_exit(
    tmp_path, mode
):
    commands = _parallel_commands(tmp_path, mode)
    contexts = [
        launch_logged_service(
            command,
            env=os.environ.copy(),
            label=f"parallel{i}",
            log_path=tmp_path / f"service{i}.log",
            url=f"http://127.0.0.1:{command[2]}",
            timeout=5,
            wait_ready=False,
        )
        for i, command in enumerate(commands)
    ]
    sentinel = subprocess.Popen(
        [sys.executable, "-c", "import time;time.sleep(120)"], start_new_session=True
    )
    expected = {
        "failure": RuntimeError,
        "timeout": TimeoutError,
        "interrupt": KeyboardInterrupt,
    }.get(mode)
    try:
        with (
            pytest.raises(expected) if expected else nullcontext(),
            start_service_group(
                contexts, timeout=0.7 if mode == "timeout" else 10
            ) as servers,
        ):
            assert len(list(tmp_path.glob("*.started"))) == 4
            assert all(service.process.poll() is None for service in servers)
            if mode == "interrupt":
                raise KeyboardInterrupt
        assert len(list(tmp_path.glob("*.started"))) == 4
        assert not any(_live(int(p.read_text())) for p in tmp_path.glob("*.pid"))
        assert sentinel.poll() is None
        for i in range(4):
            assert (tmp_path / f"service{i}.command.json").is_file()
    finally:
        sentinel.terminate()
        sentinel.wait(timeout=5)


def test_sigterm_unwinds_parallel_group_and_stops_all_four(tmp_path):
    import json
    import signal
    import time

    commands = _parallel_commands(tmp_path, "normal")
    commands_file = tmp_path / "commands.json"
    commands_file.write_text(json.dumps(commands))
    driver = tmp_path / "parallel_driver.py"
    driver.write_text("""import json,os,sys,time
from pathlib import Path
from services import install_shutdown_handlers,launch_logged_service,start_service_group
root=Path(sys.argv[1]);commands=json.loads((root/"commands.json").read_text())
install_shutdown_handlers()
contexts=[launch_logged_service(c,env=os.environ.copy(),label=str(i),log_path=root/("p"+str(i)+".log"),url="http://127.0.0.1:"+c[2],timeout=10,wait_ready=False) for i,c in enumerate(commands)]
with start_service_group(contexts,timeout=10) as servers:
 (root/"ready.json").write_text(json.dumps([s.process.pid for s in servers]))
 while True:time.sleep(60)
""")
    process = subprocess.Popen(
        [sys.executable, str(driver), str(tmp_path)], start_new_session=True
    )
    try:
        deadline = time.monotonic() + 15
        while not (tmp_path / "ready.json").exists():
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=15) != 0
        assert not any(_live(int(p.read_text())) for p in tmp_path.glob("*.pid"))
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
