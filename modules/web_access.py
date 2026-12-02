"""Access controls shared by the local Flask interfaces."""
import hmac
import os
from urllib.parse import urlsplit

from flask import Response, abort, request


def configure_access(app):
    @app.before_request
    def authorize():
        operator = os.getenv("SAFEGUARD_OPERATOR_PASSWORD")
        viewer = os.getenv("SAFEGUARD_VIEWER_PASSWORD")
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("Origin")
            if origin and urlsplit(origin).netloc != request.host:
                abort(403)
        if not operator and not viewer:
            if request.remote_addr not in {"127.0.0.1", "::1"} or urlsplit(request.host_url).hostname not in {"127.0.0.1", "::1", "localhost"}:
                abort(403)
            return
        auth = request.authorization
        password = {"operator": operator, "viewer": viewer}.get(auth.username) if auth else None
        if not password or not hmac.compare_digest(password.encode(), (auth.password or "").encode()):
            return Response("Sign in required", 401, {"WWW-Authenticate": 'Basic realm="Safeguard"'})
        if auth.username == "viewer" and (request.method not in {"GET", "HEAD", "OPTIONS"} or request.path in {"/export_logs", "/download_logs", "/export_analytics", "/whatsapp_status"}):
            abort(403)
