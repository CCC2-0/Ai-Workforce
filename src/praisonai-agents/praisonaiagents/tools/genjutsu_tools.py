"""Genjutsu motion transfer tools (Higgsfield API).

Swaps the characters, location or style of a video while keeping its
motion. Give a source video (at least 4 seconds; anything past 30 seconds
is trimmed) and 1-8 reference images of the new look, plus an optional
prompt. The output is as long as the prepared source video.

Requires ``HF_KEY`` (or ``HF_CREDENTIALS``) set to ``KEY_ID:KEY_SECRET``.
No extra packages are needed.

Usage:
    from praisonaiagents.tools import genjutsu_motion_transfer

    result = genjutsu_motion_transfer(
        video_url="https://example.com/dance.mp4",
        image_urls=["https://example.com/astronaut.jpg"],
        prompt="The dancer becomes an astronaut on the moon",
    )
    print(result["video_url"])
"""

import math
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse

from praisonaiagents._logging import get_logger

from ._higgsfield import (
    TERMINAL_STATUSES,
    HiggsfieldClient,
    HiggsfieldError,
    check_higgsfield_available,
)

logger = get_logger(__name__)

MOTION_TRANSFER_MODEL = "higgsfield/genjutsu/motion-transfer/v1.0"

RESOLUTIONS = ("720p", "480p", "1080p")
MAX_IMAGES = 8
MAX_URL_LENGTH = 2083
MAX_PROMPT_LENGTH = 10000
MIN_SOURCE_SECONDS, MAX_SOURCE_SECONDS = 4, 30

# Standard self-serve USD rates per (rounded-up) source video second.
PRICE_PER_SECOND = {"480p": 0.1540, "720p": 0.3446, "1080p": 0.8346}


def estimate_genjutsu_cost(source_seconds: float, resolution: str = "720p") -> float:
    """Estimate the USD price of one Genjutsu motion transfer.

    Billing uses the source video length, rounded up to a whole second and
    capped at 30 seconds (longer videos are trimmed).
    """
    if resolution not in PRICE_PER_SECOND:
        raise HiggsfieldError(f"resolution must be one of {', '.join(RESOLUTIONS)} (got {resolution!r})")
    billed = min(math.ceil(source_seconds), MAX_SOURCE_SECONDS)
    return round(PRICE_PER_SECOND[resolution] * billed, 4)


def _check_url(name: str, url: Any) -> None:
    if not isinstance(url, str) or not url:
        raise HiggsfieldError(f"{name} must be a non-empty URL string")
    if len(url) > MAX_URL_LENGTH:
        raise HiggsfieldError(f"{name} is longer than {MAX_URL_LENGTH} characters")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HiggsfieldError(f"{name} must be a public http(s) URL (got {url[:100]!r})")


def _build_payload(
    video_url: str,
    image_urls: Union[str, List[str]],
    prompt: str,
    resolution: str,
) -> Dict[str, Any]:
    _check_url("video_url", video_url)
    if isinstance(image_urls, str):
        image_urls = [image_urls]
    if not isinstance(image_urls, (list, tuple)) or not 1 <= len(image_urls) <= MAX_IMAGES:
        raise HiggsfieldError(f"image_urls must hold 1 to {MAX_IMAGES} image URLs")
    for i, url in enumerate(image_urls):
        _check_url(f"image_urls[{i}]", url)
    prompt = prompt or ""
    if not isinstance(prompt, str):
        raise HiggsfieldError("prompt must be a string")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise HiggsfieldError(f"prompt is longer than {MAX_PROMPT_LENGTH} characters")
    if resolution not in RESOLUTIONS:
        raise HiggsfieldError(f"resolution must be one of {', '.join(RESOLUTIONS)} (got {resolution!r})")
    return {
        "prompt": prompt,
        "video_url": video_url,
        "image_urls": list(image_urls),
        "resolution": resolution,
    }


class GenjutsuTools(HiggsfieldClient):
    """Genjutsu motion transfer on the Higgsfield API."""

    def motion_transfer(
        self,
        video_url: str,
        image_urls: Union[str, List[str]],
        prompt: str = "",
        resolution: str = "720p",
        source_seconds: Optional[float] = None,
        wait: bool = True,
    ) -> Dict[str, Any]:
        """Restyle a video with new characters, location or style, keeping its motion.

        source_seconds, if known, adds estimated_cost_usd to the result.
        Returns a dict with request_id, status and video_url (when
        completed), or {"error": ...}.
        """
        try:
            payload = _build_payload(video_url, image_urls, prompt, resolution)
            cost = None
            if source_seconds is not None:
                if source_seconds < MIN_SOURCE_SECONDS:
                    raise HiggsfieldError(f"the source video must be at least {MIN_SOURCE_SECONDS} seconds long")
                cost = estimate_genjutsu_cost(source_seconds, resolution)
            queued = self.submit(MOTION_TRANSFER_MODEL, payload)
            request_id = queued.get("request_id")
            if not request_id:
                return {"error": f"No request_id in response: {queued}"}
            if not wait or queued.get("status") in TERMINAL_STATUSES:
                return self._summarize(queued, estimated_cost_usd=cost)
            result = self.wait(request_id, queued.get("status_url"))
            return self._summarize(result, estimated_cost_usd=cost)
        except HiggsfieldError as e:
            logger.error("Genjutsu motion transfer failed: %s", e)
            return {"error": str(e)}

    def video_status(self, request_id: str) -> Dict[str, Any]:
        """Check a request's status without waiting."""
        try:
            return self._summarize(self.status(request_id))
        except HiggsfieldError as e:
            return {"error": str(e)}


# ── Agent-facing functions ──────────────────────────────────────────────────

def genjutsu_motion_transfer(
    video_url: str,
    image_urls: List[str],
    prompt: str = "",
    resolution: str = "720p",
) -> Dict[str, Any]:
    """Swap the characters, location or style of a video while keeping its motion.

    Args:
        video_url: Public URL of the source video, at least 4 seconds (trimmed to 30).
        image_urls: 1 to 8 public URLs of reference images showing the new look.
        prompt: Optional description of the change.
        resolution: "480p", "720p" or "1080p".

    Returns:
        Dict with request_id, status and video_url, or error.
    """
    return GenjutsuTools().motion_transfer(
        video_url=video_url, image_urls=image_urls, prompt=prompt, resolution=resolution,
    )


def genjutsu_video_status(request_id: str) -> Dict[str, Any]:
    """Check the status of a Genjutsu motion transfer request.

    Args:
        request_id: The request_id returned by genjutsu_motion_transfer.

    Returns:
        Dict with request_id, status and video_url once completed, or error.
    """
    return GenjutsuTools().video_status(request_id)


for _fn in (genjutsu_motion_transfer, genjutsu_video_status):
    _fn.check_availability = check_higgsfield_available  # type: ignore[attr-defined]
del _fn

# Alias for simple usage: from praisonaiagents.tools import genjutsu
genjutsu = genjutsu_motion_transfer
