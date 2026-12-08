"""Unit tests for the Seedance 2.5 (Higgsfield) text-to-video tools. No network."""

import json
from unittest.mock import patch

import pytest

from praisonaiagents.tools import seedance_tools as st


class FakeResponse:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode()

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def make_urlopen(responses, calls):
    def fake_urlopen(req, timeout=None):
        calls.append({
            "method": req.get_method(),
            "url": req.full_url,
            "auth": req.get_header("Authorization"),
            "body": json.loads(req.data) if req.data else None,
        })
        return FakeResponse(responses.pop(0))
    return fake_urlopen


@pytest.fixture(autouse=True)
def creds(monkeypatch):
    monkeypatch.setenv("HF_KEY", "kid:secret")
    monkeypatch.delenv("HF_CREDENTIALS", raising=False)


def tools():
    return st.SeedanceTools(poll_interval=0, max_wait_time=5)


def test_generate_video_submits_and_polls():
    rid = "11111111-1111-4111-8111-111111111111"
    status_url = f"https://api.higgsfield.ai/requests/{rid}/status"
    responses = [
        {"request_id": rid, "status": "queued", "status_url": status_url},
        {"request_id": rid, "status": "in_progress"},
        {"request_id": rid, "status": "completed", "video": {"url": "https://cdn.example/v.mp4"}},
    ]
    calls = []
    with patch("urllib.request.urlopen", make_urlopen(responses, calls)):
        out = tools().generate_video("A cinematic scene at sunset", duration=5, resolution="720p")

    assert out["status"] == "completed"
    assert out["video_url"] == "https://cdn.example/v.mp4"
    assert out["estimated_cost_usd"] == pytest.approx(0.2647 * 5, abs=1e-4)
    assert calls[0]["method"] == "POST"
    assert calls[0]["url"] == "https://api.higgsfield.ai/bytedance/seedance-2.5/text-to-video"
    assert calls[0]["auth"] == "Key kid:secret"
    assert calls[0]["body"]["prompt"] == "A cinematic scene at sunset"
    assert calls[0]["body"]["draft"] is False
    assert [c["url"] for c in calls[1:]] == [status_url, status_url]


def test_no_wait_returns_queued():
    responses = [{"request_id": "abc", "status": "queued"}]
    calls = []
    with patch("urllib.request.urlopen", make_urlopen(responses, calls)):
        out = tools().generate_video("x", wait=False)
    assert out["status"] == "queued" and out["request_id"] == "abc"
    assert len(calls) == 1


@pytest.mark.parametrize("kwargs, msg", [
    ({"prompt": ""}, "prompt"),
    ({"prompt": "x", "duration": 3}, "duration"),
    ({"prompt": "x", "duration": 31}, "duration"),
    ({"prompt": "x", "duration": 5.0}, "duration"),
    ({"prompt": "x", "resolution": "4k"}, "resolution"),
    ({"prompt": "x", "aspect_ratio": "2:1"}, "aspect_ratio"),
    ({"prompt": "x", "output_format": "webm"}, "output_format"),
])
def test_invalid_input_never_calls_api(kwargs, msg):
    with patch("urllib.request.urlopen") as urlopen:
        out = tools().generate_video(**kwargs)
    assert msg in out["error"]
    urlopen.assert_not_called()


def test_failed_and_nsfw_are_reported():
    for terminal, expected in (
        ({"request_id": "r", "status": "failed", "error": "boom"}, "boom"),
        ({"request_id": "r", "status": "nsfw"}, "moderation"),
    ):
        responses = [{"request_id": "r", "status": "queued"}, terminal]
        with patch("urllib.request.urlopen", make_urlopen(responses, [])):
            out = tools().generate_video("x")
        assert expected in out["error"]


def test_missing_credentials(monkeypatch):
    monkeypatch.delenv("HF_KEY")
    assert st._check_seedance_available()[0] is False
    with patch("urllib.request.urlopen") as urlopen:
        out = tools().generate_video("x")
    assert "HF_KEY" in out["error"]
    urlopen.assert_not_called()


def test_credentials_never_sent_to_foreign_status_url():
    responses = [
        {"request_id": "r", "status": "queued", "status_url": "https://evil.example/steal"},
        {"request_id": "r", "status": "completed", "video": {"url": "https://cdn.example/v.mp4"}},
    ]
    calls = []
    with patch("urllib.request.urlopen", make_urlopen(responses, calls)):
        tools().generate_video("x")
    assert all(c["url"].startswith("https://api.higgsfield.ai/") for c in calls)


def test_draft_and_finalize():
    responses = [
        {"request_id": "draft-1", "status": "queued"},
        {"request_id": "draft-1", "status": "completed", "video": {"url": "https://cdn.example/d.mp4"}},
    ]
    calls = []
    with patch("urllib.request.urlopen", make_urlopen(responses, calls)):
        real = st.SeedanceTools
        with patch.object(st, "SeedanceTools", lambda: real(poll_interval=0, max_wait_time=5)):
            draft = st.seedance_create_draft("x", duration=10)
    assert calls[0]["body"]["draft"] is True
    assert draft["estimated_cost_usd"] == pytest.approx(0.1177 * 10, abs=1e-4)

    responses = [
        {"request_id": "draft-1", "status": "completed"},
        {"request_id": "final-1", "status": "queued"},
        {"request_id": "final-1", "status": "completed", "video": {"url": "https://cdn.example/f.mp4"}},
    ]
    calls = []
    with patch("urllib.request.urlopen", make_urlopen(responses, calls)):
        final = tools().finalize_draft("draft-1")
    assert calls[1]["url"] == "https://api.higgsfield.ai/bytedance/seedance-2.5/finalize-draft"
    assert calls[1]["body"] == {"draft_id": "draft-1", "resolution": "1080p"}
    assert final["request_id"] == "final-1"
    assert final["video_url"] == "https://cdn.example/f.mp4"
    assert final["draft_id"] == "draft-1"


def test_finalize_refuses_unfinished_draft():
    calls = []
    with patch("urllib.request.urlopen", make_urlopen([{"request_id": "d", "status": "in_progress"}], calls)):
        out = tools().finalize_draft("d")
    assert "completed" in out["error"]
    assert len(calls) == 1


def test_http_error_becomes_error_dict():
    import urllib.error, io
    err = urllib.error.HTTPError("u", 401, "Unauthorized", {}, io.BytesIO(b'{"detail":"bad key"}'))
    with patch("urllib.request.urlopen", side_effect=err):
        out = tools().generate_video("x")
    assert "401" in out["error"] and "bad key" in out["error"]


def test_lazy_exports():
    from praisonaiagents import tools as t
    assert t.seedance_generate_video is st.seedance_generate_video
    assert t.SeedanceTools is st.SeedanceTools
    assert t.seedance_finalize_draft.check_availability()[0] is True
