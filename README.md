# Property Ad Prompt Generator

This repository contains a Python program that analyzes a property ad image using both
OpenAI (GPT) and Google Gemini APIs, extracts ad copy/layout metadata, and generates
structured prompts for image generation. It then uses both APIs to produce new imagery
while keeping the headline, body text, and map placement unchanged.

## Usage

```bash
export OPENAI_API_KEY="your-openai-key"
export GEMINI_API_KEY="your-gemini-key"

python3 property_ad_variations.py /path/to/ad.png --output output.json --output-dir outputs
```

If OCR is not available on your system, pass the body copy manually:

```bash
python3 property_ad_variations.py /path/to/ad.png --body-text "Your body copy here" --output output.json
```

## Optional dependencies

The script will use these optional libraries if installed:

- `pytesseract` for OCR text extraction.
- `Pillow` for image metadata (dimensions, average color).

Without these dependencies, the script still runs and emits prompts, but with limited
local image metadata (dimensions, average color) and OCR fallback data.

## API configuration

The script expects API keys in environment variables:

- `OPENAI_API_KEY` for OpenAI analysis + image generation.
- `GEMINI_API_KEY` for Gemini analysis + image generation.

You can override default model names via:

- `OPENAI_MODEL`, `OPENAI_IMAGE_MODEL`
- `GEMINI_MODEL`, `GEMINI_IMAGE_MODEL`
