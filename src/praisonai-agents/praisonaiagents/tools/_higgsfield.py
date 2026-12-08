"""Shared client for the Higgsfield inference API (queue, polling, auth).

Used by the Seedance and Genjutsu tools. Credentials come from ``HF_KEY``
or ``HF_CREDENTIALS`` (``KEY_ID:KEY_SECRET``) and are only ever sent to the
configured API host. Standard library only.
"""

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

API_BASE = "https://api.higgsfield.ai"

PENDING_STATUSES = ("queued", "in_progress")
TERMINAL_STATUSES = ("completed", "failed", "nsfw", "canceled")


class HiggsfieldError(Exception):
    """Raised for invalid input or a failed Higgsfield API call."""


def _get_credentials(api_key: Optional[str] = None) -> Optional[str]:
    return api_key or os.environ.get("HF_KEY") or os.environ.get("HF_CREDENTIALS")


def check_higgsfield_available() -> tuple[bool, str]:
    """Return (is_available, reason) for tool availability gating."""
    if not _get_credentials():
        return False, "HF_KEY (or HF_CREDENTIALS) environment variable is not set. Set it to KEY_ID:KEY_SECRET."
    return True, ""


class HiggsfieldClient:
    """Submit, poll and cancel Higgsfield requests.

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
            return check_higgsfield_available()
        return True, ""

    # ── HTTP ────────────────────────────────────────────────────────────
    def _request(self, method: str, url: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        credentials = _get_credentials(self._api_key)
        if not credentials:
            raise HiggsfieldError(check_higgsfield_available()[1])
        if not url.startswith(self.api_base + "/"):
            # Only ever send credentials to the configured API host.
            raise HiggsfieldError(f"refusing to call a URL outside {self.api_base}: {url}")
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
            raise HiggsfieldError(f"Higgsfield API returned HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise HiggsfieldError(f"Could not reach Higgsfield API: {e.reason}") from e
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError as e:
            raise HiggsfieldError(f"Higgsfield API returned invalid JSON: {raw[:200]}") from e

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
            raise HiggsfieldError(f"Request {request_id} has no cancel_url; it may already be finished")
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
                raise HiggsfieldError(
                    f"Timed out after {self.max_wait_time:.0f}s waiting for request {request_id} "
                    f"(last status: {result.get('status')}). Check it later with its status tool."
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

