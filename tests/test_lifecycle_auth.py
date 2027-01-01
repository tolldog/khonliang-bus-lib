"""Bus token on install/uninstall (bug_khonliang-bus_bd5d7d30, bus-lib side).

A real loopback HTTP server records what ``BaseAgent.from_cli(... install |
uninstall)`` sends, so the header, the resolution order and the proxy bypass
are checked on the wire. Token files live in ``tmp_path``.
"""

from __future__ import annotations

import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from khonliang_bus import BaseAgent
from khonliang_bus.auth import TOKEN_ENV, TOKEN_FILE_ENV, lifecycle_headers


class _Recorder(BaseHTTPRequestHandler):
    requests: list[tuple[str, str, str | None]] = []

    def _record(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        type(self).requests.append(
            (self.command, self.path, self.headers.get("Authorization"))
        )
        body = json.dumps({"status": "ok"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_POST = _record
    do_DELETE = _record

    def log_message(self, *args):  # keep test output quiet
        pass


@pytest.fixture
def bus():
    _Recorder.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", _Recorder.requests
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    """No ambient token: empty HOME, env var unset."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv(TOKEN_FILE_ENV, raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    return home


def _token_file(path, token=None):
    token = token or secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(token + "\n")
    path.chmod(0o600)
    return token


def _run(bus_url, command, *extra):
    with pytest.raises(SystemExit) as exc:
        BaseAgent.from_cli(["--id", "auth-agent", "--bus", bus_url, *extra, command])
    return exc.value.code


def test_token_file_flag_sent_on_install_and_uninstall(bus, tmp_path, capsys, monkeypatch):
    url, requests = bus
    monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN", "test-origin")
    token = _token_file(tmp_path / "tok")
    assert _run(url, "install", "--token-file", str(tmp_path / "tok")) == 0
    assert _run(url, "uninstall", "--token-file", str(tmp_path / "tok")) == 0
    assert requests == [
        ("POST", "/v1/install", f"Bearer {token}"),
        ("DELETE", "/v1/install/auth-agent", f"Bearer {token}"),
    ]
    out = capsys.readouterr()
    assert token not in out.out and token not in out.err


def test_resolution_order(bus, tmp_path, monkeypatch, _isolated_env):
    url, requests = bus
    default = _token_file(_isolated_env / ".khonliang" / "bus.token")
    _run(url, "install")
    monkeypatch.setenv(TOKEN_ENV, "test-value")
    _run(url, "install")
    env = _token_file(tmp_path / "env.token")
    monkeypatch.setenv(TOKEN_FILE_ENV, str(tmp_path / "env.token"))
    _run(url, "install")
    flag = _token_file(tmp_path / "flag.token")
    _run(url, "install", "--token-file", str(tmp_path / "flag.token"))
    assert [auth for _, _, auth in requests] == [
        f"Bearer {default}",
        "Bearer test-value",
        f"Bearer {env}",
        f"Bearer {flag}",
    ]


def test_no_lifecycle_token_sends_no_header_even_with_origin_token(bus, monkeypatch):
    url, requests = bus
    monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN", "test-origin")
    assert _run(url, "install") == 0
    assert _run(url, "uninstall") == 0
    assert [auth for _, _, auth in requests] == [None, None]


def test_direct_call_resolves_env_token(bus, tmp_path, monkeypatch):
    """Callers with their own CLI (dispatcher) call _do_install() bare."""
    url, requests = bus
    token = _token_file(tmp_path / "env.token")
    monkeypatch.setenv(TOKEN_FILE_ENV, str(tmp_path / "env.token"))
    agent = BaseAgent(agent_id="auth-agent", bus_url=url)
    agent._do_install()
    agent._do_uninstall()
    assert [auth for _, _, auth in requests] == [f"Bearer {token}"] * 2


def test_ambient_proxy_not_used(bus, tmp_path, monkeypatch):
    """A proxy would receive the token; the request must go to the bus."""
    url, requests = bus
    for var in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(var, "http://127.0.0.1:1")
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    token = _token_file(tmp_path / "tok")
    assert _run(url, "install", "--token-file", str(tmp_path / "tok")) == 0
    assert requests == [("POST", "/v1/install", f"Bearer {token}")]


def test_default_token_only_for_local_bus(tmp_path, monkeypatch, _isolated_env):
    token = _token_file(_isolated_env / ".khonliang" / "bus.token")
    expected = {"Authorization": f"Bearer {token}"}
    for local in ("http://localhost:8788", "http://127.0.0.1:8788",
                  "http://[::1]:8788", "unix:///tmp/bus.sock"):
        assert lifecycle_headers(local) == expected
    assert lifecycle_headers("http://bus.example:8788") == {}
    # An explicitly chosen file goes to whichever bus the caller names.
    explicit = _token_file(tmp_path / "remote.token")
    assert lifecycle_headers("http://bus.example:8788", str(tmp_path / "remote.token")) == {
        "Authorization": f"Bearer {explicit}"
    }
    monkeypatch.setenv(TOKEN_FILE_ENV, str(tmp_path / "remote.token"))
    assert lifecycle_headers("http://bus.example:8788") == {
        "Authorization": f"Bearer {explicit}"
    }


@pytest.mark.parametrize(
    "content", [None, b"\n", b"two words\n", b"bad\x7ftoken\n", b"tok\xe9secret\n"]
)
def test_bad_explicit_token_file_errors_without_request(bus, tmp_path, capsys, content):
    url, requests = bus
    path = tmp_path / "tok"
    if content is not None:
        path.write_bytes(content)
    assert _run(url, "install", "--token-file", str(path)) == 2
    err = capsys.readouterr().err
    assert "cannot use bus token file" in err
    assert "secret" not in err and "words" not in err and "0xe9" not in err
    assert requests == []


def test_unexpandable_token_path_errors_without_request(bus, capsys):
    url, requests = bus
    path = "~no-such-user-bd5d7d30/bus.token"
    assert _run(url, "install", "--token-file", path) == 2
    assert "cannot use bus token file" in capsys.readouterr().err
    assert requests == []


def test_empty_default_token_file_sends_no_header(bus, _isolated_env):
    url, requests = bus
    (_isolated_env / ".khonliang").mkdir()
    (_isolated_env / ".khonliang" / "bus.token").write_text("\n")
    assert _run(url, "install") == 0
    assert requests == [("POST", "/v1/install", None)]
