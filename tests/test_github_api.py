"""Calls to GitHub: a read survives a cut connection, and a write is never sent twice."""

import http.client
import io
import urllib.error

import pytest

from biofuzz import issues


def _api(monkeypatch, answers):
    """An API whose tries get these answers in turn, and the list of the methods that it sent."""
    sent = []

    def urlopen(req, timeout):
        sent.append(req.get_method())
        answer = answers[len(sent) - 1]
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer)

    monkeypatch.setattr(issues.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(issues.time, "sleep", lambda seconds: None)
    return issues.github_api("me/bio-fuzz", ""), sent


def _http(code):
    return urllib.error.HTTPError("https://api.github.com", code, "", {}, None)


def test_a_read_is_tried_again_after_a_temporary_error(monkeypatch):
    cut = http.client.RemoteDisconnected("Remote end closed connection without response")
    api, sent = _api(monkeypatch, [cut, _http(502), b'[{"number": 1}]'])
    assert api("GET", "issues", None) == [{"number": 1}]
    assert len(sent) == 3


def test_a_read_gives_up_after_three_tries(monkeypatch):
    api, sent = _api(monkeypatch, [http.client.IncompleteRead(b"")] * 4)
    with pytest.raises(http.client.IncompleteRead):
        api("GET", "issues", None)
    assert len(sent) == 3


@pytest.mark.parametrize("method, error", [
    ("GET", _http(404)), ("POST", http.client.RemoteDisconnected("cut")), ("PATCH", _http(502)),
])
def test_writes_and_final_answers_are_not_tried_again(monkeypatch, method, error):
    api, sent = _api(monkeypatch, [error, b"{}"])
    with pytest.raises(type(error)):
        api(method, "issues/1", None)
    assert len(sent) == 1
