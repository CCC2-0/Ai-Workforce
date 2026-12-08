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
from typing import Any, Dict

from praisonaiagents._logging import get_logger

from ._higgsfield import (
    API_BASE,  # noqa: F401  (re-exported)
    TERMINAL_STATUSES,
    HiggsfieldClient,
    HiggsfieldError,
    check_higgsfield_available,
)

logger = get_logger(__name__)

SeedanceError = HiggsfieldError
_check_seedance_available = check_higgsfield_available

TEXT_TO_VIDEO_MODEL = "bytedance/seedance-2.5/text-to-video"
FINALIZE_DRAFT_MODEL = "bytedance/seedance-2.5/finalize-draft"

RESOLUTIONS = ("480p", "720p", "1080p")
ASPECT_RATIOS = ("16:9", "4:3", "1:1", "3:4", "9:16", "21:9")
BITRATE_MODES = ("standard", "high")
OUTPUT_FORMATS = ("mp4", "mov")
MIN_DURATION, MAX_DURATION = 4, 30

# Standard self-serve USD rates per output second (no video input).
PRICE_PER_SECOND = {"480p": 0.1177, "720p": 0.2647, "1080p": 0.6518}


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


class SeedanceTools(HiggsfieldClient):
    """Seedance 2.5 text-to-video on the Higgsfield API."""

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
