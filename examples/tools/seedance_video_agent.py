"""Make videos with Seedance 2.5 (Higgsfield) from an agent.

Setup:
    export HF_KEY="YOUR_KEY_ID:YOUR_KEY_SECRET"
    export OPENAI_API_KEY=...   # or any LLM the Agent uses

Each second of video is billed (about $0.12/s at 480p, $0.26/s at 720p,
$0.65/s at 1080p), so the agent is told to draft first.
"""

from praisonaiagents import Agent
from praisonaiagents.tools import (
    seedance_create_draft,
    seedance_finalize_draft,
    seedance_generate_video,
    seedance_video_status,
)

agent = Agent(
    name="Video Producer",
    instructions=(
        "You make short videos with Seedance 2.5. Write a vivid, concrete prompt "
        "(subject, action, setting, camera, lighting, sound). Start with "
        "seedance_create_draft and share the preview link. Only call "
        "seedance_finalize_draft when the user approves the draft. Always report "
        "the video URL and the estimated cost."
    ),
    tools=[seedance_create_draft, seedance_finalize_draft, seedance_generate_video, seedance_video_status],
)

if __name__ == "__main__":
    agent.start("Draft an 8 second vertical video of a barista pouring latte art at sunrise.")


# Restyle an existing clip, keeping its motion, with Genjutsu:
#
#     from praisonaiagents.tools import genjutsu_motion_transfer
#     restyled = genjutsu_motion_transfer(
#         video_url="https://example.com/dance.mp4",      # 4-30 s source
#         image_urls=["https://example.com/robot.png"],   # 1-8 references
#         prompt="The dancer becomes a chrome robot on a neon rooftop",
#     )
#     print(restyled.get("video_url") or restyled["error"])
