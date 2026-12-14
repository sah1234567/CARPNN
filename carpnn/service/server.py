"""Zero-dependency HTTP REST API server for CARPNN (Requirement #9)."""

from __future__ import annotations

import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .. import config
from .manager import JobExecutor, JobManager, ServiceError


MAX_HTTP_BODY_BYTES = 40 * 1024 * 1024  # 40 MiB


class CARPNNHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        manager: JobManager,
    ) -> None:
        self.manager = manager
        super().__init__(server_address, CARPNNRequestHandler)


class CARPNNRequestHandler(BaseHTTPRequestHandler):
    server: CARPNNHTTPServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep stdout clean during tests; service runner redirects logs explicitly.
        pass

    def _send_json(self, status_code: int, payload: Any) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        data = path.read_bytes()
        ctype, _ = mimetypes.guess_type(path.name)
        if not ctype:
            if path.suffix in (".pdb", ".tsv", ".fasta", ".fa", ".log"):
                ctype = "text/plain; charset=utf-8"
            else:
                ctype = "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _check_auth(self) -> None:
        expected = self.server.manager.deployment.api_key
        if not expected:
            return
        provided = self.headers.get("X-API-Key")
        if not provided or not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
            raise ServiceError(401, "UNAUTHORIZED", "Invalid or missing X-API-Key header.")

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ServiceError(400, "INVALID_CONTENT_LENGTH", "Invalid Content-Length header.") from exc
        if length < 0 or length > MAX_HTTP_BODY_BYTES:
            raise ServiceError(413, "PAYLOAD_TOO_LARGE", "Request body exceeds maximum allowed size.")
        if length == 0:
            return {}
        raw_bytes = self.rfile.read(length)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise ServiceError(400, "INVALID_JSON", f"Failed to parse JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ServiceError(400, "INVALID_JSON", "JSON request body must be an object.")
        return parsed

    def _dispatch(self, method: str) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        try:
            if method == "GET" and path == "/health":
                self._send_json(200, self.server.manager.health())
                return

            self._check_auth()

            if method == "GET" and path == "/api/v1/defaults":
                self._send_json(200, self.server.manager.defaults_payload())
                return

            if method == "GET" and path == "/api/v1/jobs":
                limit = int(query.get("limit", ["100"])[0])
                self._send_json(200, {"jobs": self.server.manager.list_jobs(limit=limit)})
                return

            if method == "POST" and path == "/api/v1/jobs":
                body = self._read_json_body()
                snapshot = self.server.manager.submit_job(body)
                self._send_json(202, snapshot)
                return

            if method == "POST" and path == "/api/v1/jobs/validate":
                self._send_json(200, self.server.manager.validate_job(self._read_json_body()))
                return

            if path.startswith("/api/v1/jobs/"):
                remainder = path[len("/api/v1/jobs/") :]
                parts = remainder.split("/")
                job_id = unquote(parts[0])

                if len(parts) == 1 and method == "GET":
                    self._send_json(200, self.server.manager.get_job(job_id))
                    return

                if len(parts) == 1 and method == "DELETE":
                    self._send_json(200, self.server.manager.delete_job(job_id))
                    return

                if len(parts) == 2 and parts[1] == "report" and method == "GET":
                    self._send_json(200, self.server.manager.get_report(job_id))
                    return

                if len(parts) == 2 and parts[1] == "cancel" and method == "POST":
                    self._send_json(200, self.server.manager.cancel_job(job_id))
                    return

                if len(parts) >= 3 and parts[1] == "artifacts" and method == "GET":
                    rel_path = "/".join(unquote(p) for p in parts[2:])
                    artifact = self.server.manager.resolve_artifact_path(job_id, rel_path)
                    self._send_file(artifact)
                    return

            raise ServiceError(404, "NOT_FOUND", f"No route matches {method} {path}")
        except ServiceError as exc:
            self._send_json(exc.status_code, {"error": {"code": exc.code, "message": exc.message}})
        except Exception as exc:
            self._send_json(500, {"error": {"code": "INTERNAL_ERROR", "message": f"{type(exc).__name__}: {exc}"}})

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")


def create_server(
    deployment: config.DeploymentConfig | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
    executor: JobExecutor | None = None,
) -> tuple[CARPNNHTTPServer, JobManager]:
    cfg = deployment or config.DeploymentConfig.load()
    manager = JobManager(cfg, executor=executor)
    manager.start()
    bind_host = host if host is not None else cfg.host
    bind_port = port if port is not None else cfg.port
    server = CARPNNHTTPServer((bind_host, bind_port), manager)
    return server, manager


def serve_forever(
    deployment: config.DeploymentConfig | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
) -> None:
    server, manager = create_server(deployment, host=host, port=port)
    bind_host, bind_port = server.server_address[:2]
    print(f"CARPNN service listening on http://{bind_host}:{bind_port} (output_dir={manager.deployment.output_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        manager.shutdown()
