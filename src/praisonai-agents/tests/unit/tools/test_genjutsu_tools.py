"""Unit tests for the Genjutsu motion transfer (Higgsfield) tools. No network."""

import json
from unittest.mock import patch

import pytest

from praisonaiagents.tools import genjutsu_tools as gt

VIDEO = "https://example.com/input.mp4"
IMAGE = "https://example.com/input.jpg"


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
    return gt.GenjutsuTools(poll_interval=0, max_wait_time=5)


def test_motion_transfer_submits_and_polls():
    rid = "22222222-2222-4222-8222-222222222222"
    responses = [
        {"request_id": rid, "status": "queued", "status_url": f"https://api.higgsfield.ai/requests/{rid}/status"},
        {"request_id": rid, "status": "in_progress"},
        {"request_id": rid, "status": "completed", "video": {"url": "https://cdn.example/out.mp4"}},
    ]
    calls = []
    with patch("urllib.request.urlopen", make_urlopen(responses, calls)):
        out = tools().motion_transfer(VIDEO, [IMAGE], prompt="an astronaut", source_seconds=7.2)

    assert out["status"] == "completed"
    assert out["video_url"] == "https://cdn.example/out.mp4"
    assert out["estimated_cost_usd"] == pytest.approx(0.3446 * 8, abs=1e-4)
    assert calls[0]["url"] == "https://api.higgsfield.ai/higgsfield/genjutsu/motion-transfer/v1.0"
    assert calls[0]["auth"] == "Key kid:secret"
    assert calls[0]["body"] == {
        "prompt": "an astronaut", "video_url": VIDEO, "image_urls": [IMAGE], "resolution": "720p",
    }
    assert len(calls) == 3


def test_single_image_string_is_wrapped_and_prompt_defaults_empty():
    calls = []
    with patch("urllib.request.urlopen", make_urlopen([{"request_id": "r", "status": "queued"}], calls)):
        out = tools().motion_transfer(VIDEO, IMAGE, wait=False)
    assert out["status"] == "queued"
    assert calls[0]["body"]["image_urls"] == [IMAGE]
    assert calls[0]["body"]["prompt"] == ""
    assert "estimated_cost_usd" not in out


@pytest.mark.parametrize("kwargs, msg", [
    ({"video_url": "", "image_urls": [IMAGE]}, "video_url"),
    ({"video_url": "file:///etc/passwd", "image_urls": [IMAGE]}, "video_url"),
    ({"video_url": VIDEO, "image_urls": []}, "image_urls"),
    ({"video_url": VIDEO, "image_urls": [IMAGE] * 9}, "image_urls"),
    ({"video_url": VIDEO, "image_urls": ["not a url"]}, "image_urls[0]"),
    ({"video_url": "https://x.example/" + "a" * 2100, "image_urls": [IMAGE]}, "longer"),
    ({"video_url": VIDEO, "image_urls": [IMAGE], "prompt": "p" * 10001}, "prompt"),
    ({"video_url": VIDEO, "image_urls": [IMAGE], "resolution": "4k"}, "resolution"),
    ({"video_url": VIDEO, "image_urls": [IMAGE], "source_seconds": 3}, "at least 4"),
])
def test_invalid_input_never_calls_api(kwargs, msg):
    with patch("urllib.request.urlopen") as urlopen:
        out = tools().motion_transfer(**kwargs)
    assert msg in out["error"]
    urlopen.assert_not_called()


def test_cost_estimate_rounds_up_and_caps_at_30s():
    assert gt.estimate_genjutsu_cost(4.0, "480p") == pytest.approx(0.1540 * 4, abs=1e-4)
    assert gt.estimate_genjutsu_cost(4.01, "1080p") == pytest.approx(0.8346 * 5, abs=1e-4)
    assert gt.estimate_genjutsu_cost(95, "720p") == pytest.approx(0.3446 * 30, abs=1e-4)


def test_failed_request_is_reported():
    responses = [{"request_id": "r", "status": "queued"}, {"request_id": "r", "status": "failed", "error": "bad video"}]
    with patch("urllib.request.urlopen", make_urlopen(responses, [])):
        out = tools().motion_transfer(VIDEO, [IMAGE])
    assert out["error"] == "bad video"


def test_missing_credentials(monkeypatch):
    monkeypatch.delenv("HF_KEY")
    with patch("urllib.request.urlopen") as urlopen:
        out = gt.genjutsu_motion_transfer(VIDEO, [IMAGE])
    assert "HF_KEY" in out["error"]
    assert gt.genjutsu_motion_transfer.check_availability()[0] is False
    urlopen.assert_not_called()


def test_lazy_exports():
    from praisonaiagents import tools as t
    assert t.genjutsu_motion_transfer is gt.genjutsu_motion_transfer
    assert t.GenjutsuTools is gt.GenjutsuTools
    assert t.genjutsu is gt.genjutsu_motion_transfer
