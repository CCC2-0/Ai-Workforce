"""Seedance 2.5 text-to-video tools (Higgsfield API).

Generates videos of 4-30 seconds from a text prompt with ByteDance's
Seedance 2.5 model, served by Higgsfield. Supports the draft workflow:
make a cheap 480p draft, review it, then finalize the chosen draft at 1080p.

Requires the ``HF_KEY`` (or ``HF_CREDENTIALS``) environment variable set to
``KEY_ID:KEY_SECRET``. No extra packages are needed: requests use the
standard library.

Usage:
    from praisonaiagents.tools import seedance_generate_video

    result = seedance_generate_video("A cinematic scene at sunset", duration=5)
    print(result["video_url"])

    # Draft workflow
    from praisonaiagents.tools import seedance_create_draft, seedance_finalize_draft
    draft = seedance_create_draft("A fox running through snow", duration=8)
    print(draft["video_url"])            # review the 480p preview
    final = seedance_finalize_draft(draft["request_id"])
    print(final["video_url"])            # 1080p video

    # With an agent
    from praisonaiagents import Agent
    agent = Agent(tools=[seedance_generate_video])
"""

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)

API_BASE = "https://api.higgsfield.ai"
TEXT_TO_VIDEO_MODEL = "bytedance/seedance-2.5/text-to-video"
FINALIZE_DRAFT_MODEL = "bytedance/seedance-2.5/finalize-draft"

RESOLUTIONS = ("480p", "720p", "1080p")
ASPECT_RATIOS = ("16:9", "4:3", "1:1", "3:4", "9:16", "21:9")
BITRATE_MODES = ("standard", "high")
OUTPUT_FORMATS = ("mp4", "mov")
MIN_DURATION, MAX_DURATION = 4, 30

# Standard self-serve USD rates per output second (no video input).
PRICE_PER_SECOND = {"480p": 0.1177, "720p": 0.2647, "1080p": 0.6518}

PENDING_STATUSES = ("queued", "in_progress")
TERMINAL_STATUSES = ("completed", "failed", "nsfw", "canceled")


class SeedanceError(Exception):
    """Raised for invalid input or a failed Higgsfield API call."""


def _get_credentials(api_key: Optional[str] = None) -> Optional[str]:
    return api_key or os.environ.get("HF_KEY") or os.environ.get("HF_CREDENTIALS")


def _check_seedance_available() -> tuple[bool, str]:
    """Return (is_available, reason) for tool availability gating."""
    if not _get_credentials():
        return False, "HF_KEY (or HF_CREDENTIALS) environment variable is not set. Set it to KEY_ID:KEY_SECRET."
    return True, ""


def estimate_seedance_cost(duration: int = 5, resolution: str = "720p", draft: bool = False) -> float:
    """Estimate the USD price of one Seedance 2.5 text-to-video generation.

    Draft mode is always billed at the 480p rate.
    """
    rate = PRICE_PER_SECOND["480p" if draft else resolution]
    return round(rate * duration, 4)


def _build_payload(
    prompt: str,
    duration: int,
    resolution: str,
    aspect_ratio: str,
    generate_audio: bool,
    output_format: str,
    bitrate_mode: str,
    draft: bool,
) -> Dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise SeedanceError("prompt must be a non-empty string")
    if isinstance(duration, bool) or not isinstance(duration, int):
        raise SeedanceError("duration must be an integer number of seconds")
    if not MIN_DURATION <= duration <= MAX_DURATION:
        raise SeedanceError(f"duration must be between {MIN_DURATION} and {MAX_DURATION} seconds")
    for name, value, allowed in (
        ("resolution", resolution, RESOLUTIONS),
        ("aspect_ratio", aspect_ratio, ASPECT_RATIOS),
        ("output_format", output_format, OUTPUT_FORMATS),
        ("bitrate_mode", bitrate_mode, BITRATE_MODES),
    ):
        if value not in allowed:
            raise SeedanceError(f"{name} must be one of {', '.join(allowed)} (got {value!r})")
    return {
        "prompt": prompt,
        "duration": duration,
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "generate_audio": bool(generate_audio),
        "output_format": output_format,
        "bitrate_mode": bitrate_mode,
        "draft": bool(draft),
    }


class SeedanceTools:
    """Client for Seedance 2.5 text-to-video on the Higgsfield API.

    Multi-agent safe: holds only its credentials and settings.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: str = API_BASE,
        poll_interval: float = 5.0,
        max_wait_time: float = 900.0,
        request_timeout: float = 60.0,
    ):
        """
        Args:
            api_key: ``KEY_ID:KEY_SECRET``. Defaults to HF_KEY, then HF_CREDENTIALS.
            api_base: API base URL.
            poll_interval: Seconds between status checks while waiting.
            max_wait_time: Maximum seconds to wait for a request to finish.
            request_timeout: Timeout for each HTTP call.
        """
        self._api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.poll_interval = poll_interval
        self.max_wait_time = max_wait_time
        self.request_timeout = request_timeout

    def check_availability(self) -> tuple[bool, str]:
        if not _get_credentials(self._api_key):
            return _check_seedance_available()
        return True, ""

    # ── HTTP ────────────────────────────────────────────────────────────
    def _request(self, method: str, url: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        credentials = _get_credentials(self._api_key)
        if not credentials:
            raise SeedanceError(_check_seedance_available()[1])
        if not url.startswith(self.api_base + "/"):
            # Only ever send credentials to the configured API host.
            raise SeedanceError(f"refusing to call a URL outside {self.api_base}: {url}")
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Key {credentials}")
        req.add_header("Accept", "application/json")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            raise SeedanceError(f"Higgsfield API returned HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise SeedanceError(f"Could not reach Higgsfield API: {e.reason}") from e
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError as e:
            raise SeedanceError(f"Higgsfield API returned invalid JSON: {raw[:200]}") from e

    def _status_url(self, request_id: str) -> str:
        return f"{self.api_base}/requests/{request_id}/status"

    # ── Lifecycle ───────────────────────────────────────────────────────
    def submit(self, model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Submit a request without waiting. Returns the queued status (with request_id)."""
        return self._request("POST", f"{self.api_base}/{model}", payload)

    def status(self, request_id: str) -> Dict[str, Any]:
        """Get the current status of a request."""
        return self._request("GET", self._status_url(request_id))

    def cancel(self, request_id: str) -> Dict[str, Any]:
        """Cancel a queued request, using the cancel_url the API returns for it."""
        cancel_url = self.status(request_id).get("cancel_url")
        if not cancel_url:
            raise SeedanceError(f"Request {request_id} has no cancel_url; it may already be finished")
        return self._request("POST", cancel_url)

    def wait(self, request_id: str, status_url: Optional[str] = None) -> Dict[str, Any]:
        """Poll until the request reaches a terminal status or max_wait_time passes."""
        url = status_url if status_url and status_url.startswith(self.api_base + "/") else self._status_url(request_id)
        deadline = time.monotonic() + self.max_wait_time
        while True:
            result = self._request("GET", url)
            if result.get("status") in TERMINAL_STATUSES:
                return result
            if time.monotonic() >= deadline:
                raise SeedanceError(
                    f"Timed out after {self.max_wait_time:.0f}s waiting for request {request_id} "
                    f"(last status: {result.get('status')}). Check it later with seedance_video_status."
                )
            time.sleep(self.poll_interval)

    @staticmethod
    def _summarize(result: Dict[str, Any], **extra: Any) -> Dict[str, Any]:
        summary: Dict[str, Any] = {
            "request_id": result.get("request_id"),
            "status": result.get("status"),
        }
        video = result.get("video") or {}
        if video.get("url"):
            summary["video_url"] = video["url"]
        if result.get("status") == "failed":
            summary["error"] = result.get("error", "generation failed")
        elif result.get("status") == "nsfw":
            summary["error"] = "Blocked by content moderation"
        elif result.get("status") == "canceled":
            summary["error"] = "Request was canceled"
        summary.update({k: v for k, v in extra.items() if v is not None})
        summary["raw"] = result
        return summary

    # ── High level ──────────────────────────────────────────────────────
    def generate_video(
        self,
        prompt: str,
        duration: int = 5,
        resolution: str = "720p",
        aspect_ratio: str = "16:9",
        generate_audio: bool = True,
        output_format: str = "mp4",
        bitrate_mode: str = "high",
        draft: bool = False,
        wait: bool = True,
    ) -> Dict[str, Any]:
        """Generate a video from text with Seedance 2.5.

        Returns a dict with request_id, status, video_url (when completed),
        estimated_cost_usd, and error (when it failed). On bad input or an
        API error, returns {"error": ...}.
        """
        try:
            payload = _build_payload(
                prompt, duration, resolution, aspect_ratio,
                generate_audio, output_format, bitrate_mode, draft,
            )
            cost = estimate_seedance_cost(duration, resolution, draft)
            queued = self.submit(TEXT_TO_VIDEO_MODEL, payload)
            request_id = queued.get("request_id")
            if not request_id:
                return {"error": f"No request_id in response: {queued}"}
            if not wait or queued.get("status") in TERMINAL_STATUSES:
                return self._summarize(queued, estimated_cost_usd=cost, draft=draft or None)
            result = self.wait(request_id, queued.get("status_url"))
            return self._summarize(result, estimated_cost_usd=cost, draft=draft or None)
        except SeedanceError as e:
            logger.error("Seedance generation failed: %s", e)
            return {"error": str(e)}

    def finalize_draft(self, draft_id: str, resolution: str = "1080p", wait: bool = True) -> Dict[str, Any]:
        """Finalize a completed draft at 1080p. Returns a new request_id.

        draft_id is the request_id of the draft (not a video URL).
        """
        try:
            if resolution != "1080p":
                raise SeedanceError("Only 1080p is supported for finalization")
            if not draft_id:
                raise SeedanceError("draft_id is required")
            draft = self.status(draft_id)
            if draft.get("status") != "completed":
                raise SeedanceError(
                    f"Draft {draft_id} is {draft.get('status')!r}; only completed drafts can be finalized"
                )
            queued = self.submit(FINALIZE_DRAFT_MODEL, {"draft_id": draft_id, "resolution": resolution})
            request_id = queued.get("request_id")
            if not request_id:
                return {"error": f"No request_id in response: {queued}"}
            if not wait or queued.get("status") in TERMINAL_STATUSES:
                return self._summarize(queued, draft_id=draft_id)
            return self._summarize(self.wait(request_id, queued.get("status_url")), draft_id=draft_id)
        except SeedanceError as e:
            logger.error("Seedance finalization failed: %s", e)
            return {"error": str(e)}

    def video_status(self, request_id: str) -> Dict[str, Any]:
        """Check a request's status without waiting."""
        try:
            return self._summarize(self.status(request_id))
        except SeedanceError as e:
            return {"error": str(e)}


# ── Agent-facing functions ──────────────────────────────────────────────────

def seedance_generate_video(
    prompt: str,
    duration: int = 5,
    resolution: str = "720p",
    aspect_ratio: str = "16:9",
    generate_audio: bool = True,
    output_format: str = "mp4",
) -> Dict[str, Any]:
    """Generate a video from a text prompt with Seedance 2.5 and wait for it.

    Args:
        prompt: What the video should show.
        duration: Length in seconds, 4 to 30.
        resolution: "480p", "720p" or "1080p".
        aspect_ratio: "16:9", "4:3", "1:1", "3:4", "9:16" or "21:9".
        generate_audio: Whether to generate a soundtrack.
        output_format: "mp4" or "mov".

    Returns:
        Dict with request_id, status, video_url and estimated_cost_usd, or error.
    """
    return SeedanceTools().generate_video(
        prompt=prompt, duration=duration, resolution=resolution,
        aspect_ratio=aspect_ratio, generate_audio=generate_audio,
        output_format=output_format,
    )


def seedance_create_draft(
    prompt: str,
    duration: int = 5,
    aspect_ratio: str = "16:9",
    generate_audio: bool = True,
) -> Dict[str, Any]:
    """Create a cheap 480p Seedance 2.5 draft video to review before finalizing.

    Args:
        prompt: What the video should show.
        duration: Length in seconds, 4 to 30.
        aspect_ratio: "16:9", "4:3", "1:1", "3:4", "9:16" or "21:9".
        generate_audio: Whether to generate a soundtrack.

    Returns:
        Dict with request_id (pass it to seedance_finalize_draft), status,
        video_url of the preview, and estimated_cost_usd, or error.
    """
    return SeedanceTools().generate_video(
        prompt=prompt, duration=duration, aspect_ratio=aspect_ratio,
        generate_audio=generate_audio, draft=True,
    )


def seedance_finalize_draft(draft_id: str) -> Dict[str, Any]:
    """Finalize a completed Seedance 2.5 draft at 1080p and wait for it.

    Args:
        draft_id: The request_id returned by seedance_create_draft.

    Returns:
        Dict with the new request_id, status and the final video_url, or error.
    """
    return SeedanceTools().finalize_draft(draft_id)


def seedance_video_status(request_id: str) -> Dict[str, Any]:
    """Check the status of a Seedance 2.5 request.

    Args:
        request_id: The request_id of a generation, draft or finalization.

    Returns:
        Dict with request_id, status and video_url once completed, or error.
    """
    return SeedanceTools().video_status(request_id)


for _fn in (seedance_generate_video, seedance_create_draft, seedance_finalize_draft, seedance_video_status):
    _fn.check_availability = _check_seedance_available  # type: ignore[attr-defined]
del _fn

# Alias for simple usage: from praisonaiagents.tools import seedance
seedance = seedance_generate_video


if __name__ == "__main__":
    ok, reason = _check_seedance_available()
    if not ok:
        print(f"Error: {reason}")
    else:
        print(json.dumps(seedance_create_draft("A cinematic scene at sunset", duration=4), indent=2, default=str))
