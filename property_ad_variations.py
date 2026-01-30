#!/usr/bin/env python3
"""Generate prompt variants for a property ad image.

This script analyzes a property advertisement image using OpenAI (GPT) and
Google Gemini APIs, extracts structured ad copy/layout metadata, and emits
prompt variants for image generation. It then calls both APIs to generate
new imagery while preserving headline/body/map placement.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple


@dataclass
class ImageAnalysis:
    path: str
    width: Optional[int]
    height: Optional[int]
    average_color: Optional[Tuple[int, int, int]]
    extracted_lines: List[str]
    headline: Optional[str]
    body: Optional[str]


@dataclass
class PromptSet:
    prompt_name: str
    prompt: str
    openai_image_path: Optional[str] = None
    gemini_image_path: Optional[str] = None


def _try_import_pillow():
    try:
        from PIL import Image  # type: ignore
    except Exception:  # pragma: no cover - optional dependency
        return None
    return Image


def _try_import_tesseract():
    try:
        import pytesseract  # type: ignore
    except Exception:  # pragma: no cover - optional dependency
        return None
    return pytesseract


def _average_color(image):
    # Compute average color of a resized thumbnail.
    thumb = image.copy()
    thumb.thumbnail((64, 64))
    pixels = list(thumb.getdata())
    if not pixels:
        return None
    total = [0, 0, 0]
    for r, g, b in pixels:
        total[0] += r
        total[1] += g
        total[2] += b
    count = len(pixels)
    return (total[0] // count, total[1] // count, total[2] // count)


def _extract_text(image_path: str) -> List[str]:
    pytesseract = _try_import_tesseract()
    if pytesseract is None:
        return []
    try:
        text = pytesseract.image_to_string(image_path)
    except Exception:
        return []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines


def _guess_headline(lines: List[str]) -> Optional[str]:
    if not lines:
        return None
    # Choose the longest uppercase-like line as a headline.
    candidates = []
    for line in lines:
        letters = [c for c in line if c.isalpha()]
        if not letters:
            continue
        uppercase_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
        candidates.append((uppercase_ratio, len(line), line))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][2]


def _guess_body(lines: List[str], headline: Optional[str]) -> Optional[str]:
    body_lines = [line for line in lines if line != headline]
    if not body_lines:
        return None
    return " ".join(body_lines)


def analyze_image(path: str) -> ImageAnalysis:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    Image = _try_import_pillow()
    width = height = None
    average_color = None
    if Image is not None:
        with Image.open(path) as image:
            width, height = image.size
            if image.mode != "RGB":
                image = image.convert("RGB")
            average_color = _average_color(image)

    extracted_lines = _extract_text(path)
    headline = _guess_headline(extracted_lines)
    body = _guess_body(extracted_lines, headline)

    return ImageAnalysis(
        path=path,
        width=width,
        height=height,
        average_color=average_color,
        extracted_lines=extracted_lines,
        headline=headline,
        body=body,
    )


def _read_image_b64(path: str) -> str:
    with open(path, "rb") as handle:
        return base64.b64encode(handle.read()).decode("utf-8")


def _request_json(url: str, payload: dict, headers: Dict[str, str]) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # pragma: no cover - network dependent
        message = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {message}") from exc


def analyze_with_openai(image_path: str, api_key: str, model: str) -> dict:
    b64 = _read_image_b64(image_path)
    payload = {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Analyze this property advertisement image. "
                            "Return JSON with keys: headline, body, map_text, "
                            "design_notes (list), colors (list), layout_notes."
                        ),
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{b64}",
                    },
                ],
            }
        ],
        "response_format": {"type": "json_object"},
    }
    response = _request_json(
        "https://api.openai.com/v1/responses",
        payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    output_text = response.get("output", [])
    for item in output_text:
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                return json.loads(content.get("text", "{}"))
    raise RuntimeError("OpenAI response missing output_text content.")


def analyze_with_gemini(image_path: str, api_key: str, model: str) -> dict:
    b64 = _read_image_b64(image_path)
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Analyze this property advertisement image. "
                            "Return JSON with keys: headline, body, map_text, "
                            "design_notes (list), colors (list), layout_notes."
                        )
                    },
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": b64,
                        }
                    },
                ],
            }
        ],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    response = _request_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
        payload,
        headers={"Content-Type": "application/json"},
    )
    candidate = response.get("candidates", [{}])[0]
    text = candidate.get("content", {}).get("parts", [{}])[0].get("text", "{}")
    return json.loads(text)


def generate_prompts(
    analysis: ImageAnalysis,
    custom_text: Optional[str],
    openai_analysis: Optional[dict],
    gemini_analysis: Optional[dict],
) -> List[PromptSet]:
    headline = (
        custom_text
        or (openai_analysis or {}).get("headline")
        or (gemini_analysis or {}).get("headline")
        or analysis.headline
        or "<HEADLINE>"
    )
    body = (
        (openai_analysis or {}).get("body")
        or (gemini_analysis or {}).get("body")
        or analysis.body
        or "<BODY COPY>"
    )
    map_text = (
        (openai_analysis or {}).get("map_text")
        or (gemini_analysis or {}).get("map_text")
        or ""
    )

    base_prompt = (
        "Keep the exact layout, typography, map, headline, and body text as the original property ad. "
        f"Headline: '{headline}'. Body text: '{body}'. "
        f"Map text: '{map_text}'. "
        "Preserve the circular map inset and all text placement. "
        "Only replace the main property image area with the described scene. "
        "Maintain realistic lighting and upscale architectural rendering quality."
    )

    variations = [
        (
            "sunset-rain",
            base_prompt
            + " Replace the condo exterior image with the same development in a rainy sunset scene, "
            "wet reflective surfaces, moody clouds, and warm window lights."
        ),
        (
            "alternate-angle",
            base_prompt
            + " Replace the condo exterior with a bright daytime angle showing a wider view of the towers, "
            "lush landscaping, and a clear blue sky."
        ),
        (
            "interior-family",
            base_prompt
            + " Replace the property image with a cozy condo interior scene: a living room with a family, "
            "natural light, modern furnishings, and a glimpse of the skyline through large windows."
        ),
        (
            "window-view",
            base_prompt
            + " Replace the property image with an interior window view scene looking out onto the condo towers, "
            "soft morning light, and greenery in the foreground."
        ),
    ]

    return [PromptSet(prompt_name=name, prompt=prompt) for name, prompt in variations]


def generate_openai_images(
    prompts: List[PromptSet],
    api_key: str,
    model: str,
    output_dir: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for prompt in prompts:
        payload = {
            "model": model,
            "prompt": prompt.prompt,
            "size": "1024x1024",
        }
        response = _request_json(
            "https://api.openai.com/v1/images/generations",
            payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        image_data = response.get("data", [{}])[0].get("b64_json")
        if not image_data:
            raise RuntimeError("OpenAI image generation response missing b64_json.")
        output_path = os.path.join(output_dir, f"openai_{prompt.prompt_name}.png")
        with open(output_path, "wb") as handle:
            handle.write(base64.b64decode(image_data))
        prompt.openai_image_path = output_path
        time.sleep(0.5)


def generate_gemini_images(
    prompts: List[PromptSet],
    api_key: str,
    model: str,
    output_dir: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for prompt in prompts:
        payload = {
            "instances": [{"prompt": prompt.prompt}],
            "parameters": {"sampleCount": 1},
        }
        response = _request_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:predict?key={api_key}",
            payload,
            headers={"Content-Type": "application/json"},
        )
        predictions = response.get("predictions", [])
        if not predictions:
            raise RuntimeError("Gemini image generation response missing predictions.")
        image_data = predictions[0].get("bytesBase64Encoded")
        if not image_data:
            raise RuntimeError("Gemini image generation response missing bytesBase64Encoded.")
        output_path = os.path.join(output_dir, f"gemini_{prompt.prompt_name}.png")
        with open(output_path, "wb") as handle:
            handle.write(base64.b64decode(image_data))
        prompt.gemini_image_path = output_path
        time.sleep(0.5)


def build_output(
    analysis: ImageAnalysis,
    prompts: List[PromptSet],
    openai_analysis: Optional[dict],
    gemini_analysis: Optional[dict],
) -> dict:
    return {
        "analysis": asdict(analysis),
        "openai_analysis": openai_analysis,
        "gemini_analysis": gemini_analysis,
        "prompts": [asdict(prompt) for prompt in prompts],
        "notes": {
            "headline_source": "OCR" if analysis.headline else "api",
            "ocr_available": bool(analysis.extracted_lines),
            "image_analysis": "Uses optional Pillow for dimensions and average color.",
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze a property ad image and generate prompt variants for an image generation tool."
        )
    )
    parser.add_argument("image", help="Path to the property ad image")
    parser.add_argument(
        "--body-text",
        help="Override body text if OCR is unavailable or needs correction",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to write generated images",
    )
    parser.add_argument(
        "--output",
        default="output.json",
        help="Output JSON file for analysis + prompts",
    )
    parser.add_argument(
        "--openai-model",
        default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        help="OpenAI model for analysis",
    )
    parser.add_argument(
        "--openai-image-model",
        default=os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1"),
        help="OpenAI model for image generation",
    )
    parser.add_argument(
        "--gemini-model",
        default=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
        help="Gemini model for analysis",
    )
    parser.add_argument(
        "--gemini-image-model",
        default=os.getenv("GEMINI_IMAGE_MODEL", "imagen-3.0-generate-001"),
        help="Gemini model for image generation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analysis = analyze_image(args.image)
    openai_key = os.getenv("OPENAI_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not openai_key or not gemini_key:
        raise RuntimeError("OPENAI_API_KEY and GEMINI_API_KEY must be set.")

    openai_analysis = analyze_with_openai(args.image, openai_key, args.openai_model)
    gemini_analysis = analyze_with_gemini(args.image, gemini_key, args.gemini_model)
    prompts = generate_prompts(analysis, args.body_text, openai_analysis, gemini_analysis)

    generate_openai_images(prompts, openai_key, args.openai_image_model, args.output_dir)
    generate_gemini_images(prompts, gemini_key, args.gemini_image_model, args.output_dir)

    output = build_output(analysis, prompts, openai_analysis, gemini_analysis)

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print(f"Wrote prompt set to {args.output}")


if __name__ == "__main__":
    main()
