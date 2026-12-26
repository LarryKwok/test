import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent import Agent, Tools, is_loopback


@pytest.fixture
def server():
    """Fake OpenAI-compatible server that plays back scripted messages."""
    script, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": script.pop(0)}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", script, requests
    httpd.shutdown()
    httpd.server_close()


def call(name, **args):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_full_loop_writes_file_and_trace(server, tmp_path):
    url, script, requests = server
    script += [call("write_file", path="a/hi.txt", content="哈囉"), {"role": "assistant", "content": "done"}]
    trace = tmp_path / "t.jsonl"
    agent = Agent(url, "m", Tools(tmp_path / "ws"), lambda *_: True, trace)
    assert agent.run("write it") == "done"
    assert (tmp_path / "ws/a/hi.txt").read_text(encoding="utf-8") == "哈囉"
    assert requests[1]["messages"][-1]["role"] == "tool"
    events = [json.loads(line)["event"] for line in trace.read_text(encoding="utf-8").splitlines()]
    assert events == ["task", "model", "tool", "model"]


def test_denied_command_does_not_run(server, tmp_path):
    url, script, requests = server
    script += [call("run_command", command="echo x > made.txt"), {"role": "assistant", "content": "ok"}]
    Agent(url, "m", Tools(tmp_path), lambda *_: False).run("go")
    assert not (tmp_path / "made.txt").exists()
    assert "DENIED" in requests[1]["messages"][-1]["content"]


def test_step_limit(server, tmp_path):
    url, script, _ = server
    script += [call("list_files")] * 2
    assert "reached 2 steps" in Agent(url, "m", Tools(tmp_path), None, max_steps=2).run("loop")


@pytest.mark.parametrize("path", ["../secret", "/etc/passwd", "link/secret"])
def test_file_tools_stay_in_workspace(tmp_path, path):
    (tmp_path / "secret").write_text("s")
    tools = Tools(tmp_path / "ws")
    (tmp_path / "ws/link").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        tools.read_file(path)


@pytest.mark.parametrize("name,args", [("nope", "{}"), ("read_file", "{bad"), ("read_file", "[]"),
                                       ("read_file", "{}"), ("read_file", '{"path": "missing"}')])
def test_bad_calls_are_reported_to_model(tmp_path, name, args):
    agent = Agent("http://127.0.0.1:1/v1", "m", Tools(tmp_path), None)
    assert agent.call_tool(name, args).startswith("ERROR")


def test_timeout_kills_child_processes(tmp_path):
    started = time.time()
    out = Tools(tmp_path, timeout=1).run_command(f'"{sys.executable}" -c "import time; time.sleep(20)"; echo end')
    assert "timed out" in out and time.time() - started < 10


def test_unreachable_server(tmp_path):
    with pytest.raises(RuntimeError, match="cannot reach"):
        Agent("http://127.0.0.1:1/v1", "m", Tools(tmp_path), None).run("hi")


def test_loopback_check():
    assert is_loopback("http://localhost:11434/v1") and is_loopback("http://[::1]:8080/v1")
    assert not is_loopback("https://api.example.com/v1")
    assert not is_loopback("http://localhost.example.com/v1")
