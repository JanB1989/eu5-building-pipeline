from __future__ import annotations

CHROMA_KEY = "#00ff00"

ICON_DESIGN_GUIDANCE = (
    "Use a simple 2D painted EU5-style building icon, not a detailed 3D diorama. "
    "Prefer a frontal or near-frontal view with one dominant structure filling "
    "85-95% of the square canvas. Keep the element count low: one main building "
    "or object cluster plus at most one or two support props. Use chunky shapes, "
    "a clear silhouette, readable edges, moderate contrast, no text, no frame, "
    "no complex background, and no tiny clutter."
)

TRANSPARENT_ICON_GUIDANCE = (
    f"Create the subject on a perfectly flat solid {CHROMA_KEY} chroma-key "
    "background for local background removal. The background must be one uniform "
    "color with no shadows, gradients, texture, reflections, floor plane, or "
    "lighting variation. Keep the subject separated from the background with "
    "crisp edges and small padding. Do not use the chroma-key color in the subject."
)


def build_icon_prompt(subject_prompt: str) -> str:
    """Combine a building-specific prompt with the project's icon style rules."""
    return "\n\n".join(
        [
            subject_prompt.strip(),
            ICON_DESIGN_GUIDANCE,
            TRANSPARENT_ICON_GUIDANCE,
        ]
    )
