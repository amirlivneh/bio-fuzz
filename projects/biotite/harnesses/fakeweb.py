"""Web services that live inside the harness, for ``biotite.database``.

The database clients talk to their servers through ``requests``. This module replaces the one place
where ``requests`` sends a prepared request, so no connection leaves the process: a handler that the
harness chose gets the request (method, address, query values, form values, body) and gives the
status, headers and body of the answer. Every request is kept in ``WEB.calls``, so a harness can
check what a client asked for as well as what it made of the answer.

Pauses that a client takes to spare a server go to ``WEB.sleeps`` instead of the clock.
"""

from __future__ import annotations

import socket
import types
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlsplit

import requests
from requests.structures import CaseInsensitiveDict


@dataclass
class Call:
    """One request as the server sees it."""

    method: str
    url: str  # without the query part
    params: dict  # query values
    form: dict  # values of a form body
    body: bytes
    headers: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        text = f"{self.method} {self.url}"
        if self.params:
            text += f" ? {self.params}"
        if self.form:
            text += f" form {self.form}"
        return text


@dataclass
class Reply:
    status: int = 200
    body: bytes | str = b""
    content_type: str = "text/plain"
    headers: dict = field(default_factory=dict)


class Web:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.calls: list[Call] = []
        self.sleeps: list[float] = []
        self.handler = lambda call: Reply(404, "no handler")

    def serve(self, request: requests.PreparedRequest) -> requests.Response:
        parts = urlsplit(request.url)
        body = request.body or b""
        if isinstance(body, str):
            body = body.encode()
        form = {}
        if request.headers.get("Content-Type", "").startswith("application/x-www-form-urlencoded"):
            form = dict(parse_qsl(body.decode(), keep_blank_values=True))
        call = Call(request.method, f"{parts.scheme}://{parts.netloc}{parts.path}", dict(parse_qsl(parts.query, keep_blank_values=True)), form, body, dict(request.headers))
        self.calls.append(call)
        reply = self.handler(call)
        response = requests.Response()
        response.status_code = reply.status
        response.reason = {200: "OK", 204: "No Content", 400: "Bad Request", 404: "Not Found", 500: "Internal Server Error", 503: "Service Unavailable"}.get(reply.status, "Status")
        response.headers = CaseInsensitiveDict({"Content-Type": reply.content_type, **reply.headers})
        response._content = reply.body.encode() if isinstance(reply.body, str) else reply.body
        response.encoding = requests.utils.get_encoding_from_headers(response.headers)
        response.url = request.url
        response.request = request
        return response


WEB = Web()


def _send(self, request, **kwargs):
    return WEB.serve(request)


def _no_network(self, *args, **kwargs):
    raise OSError("biofuzz: the harness must not open a network connection")


requests.adapters.HTTPAdapter.send = _send
socket.socket.connect = _no_network

import biotite.database.pubchem.throttle as _throttle  # noqa: E402 - after the patches, and after the harness imported biotite

_throttle.time = types.SimpleNamespace(sleep=lambda seconds: WEB.sleeps.append(seconds))
