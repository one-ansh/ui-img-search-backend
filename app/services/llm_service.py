# app/services/llm_service.py
"""
Multi-provider LLM service for AI-powered component search.
Supports Google Gemini, OpenAI, and Anthropic with automatic fallback.
"""
import os
import base64
from typing import Optional, Tuple

# Provider enum
PROVIDER_GITHUB = "github"
PROVIDER_GEMINI = "gemini"
PROVIDER_OPENAI = "openai"
PROVIDER_ANTHROPIC = "anthropic"

# Provider order for fallback (GitHub first since it's free with PAT)
PROVIDER_ORDER = [PROVIDER_GITHUB, PROVIDER_GEMINI, PROVIDER_OPENAI, PROVIDER_ANTHROPIC]


def get_available_providers() -> list:
    """Return list of providers with configured API keys."""
    available = []
    
    github_token = os.getenv("GITHUB_TOKEN")
    google_key = os.getenv("GOOGLE_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    
    if github_token:
        print(f"[LLM] Found GITHUB_TOKEN: {github_token[:8]}...")
        available.append(PROVIDER_GITHUB)
    if google_key:
        print(f"[LLM] Found GOOGLE_API_KEY: {google_key[:8]}...")
        available.append(PROVIDER_GEMINI)
    if openai_key:
        print(f"[LLM] Found OPENAI_API_KEY: {openai_key[:8]}...")
        available.append(PROVIDER_OPENAI)
    if anthropic_key:
        print(f"[LLM] Found ANTHROPIC_API_KEY: {anthropic_key[:8]}...")
        available.append(PROVIDER_ANTHROPIC)
    
    return available


def encode_image_base64(image_path: str) -> str:
    """Encode image file to base64 string."""
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def get_image_mime_type(image_path: str) -> str:
    """Get MIME type from image file extension."""
    ext = image_path.lower().split(".")[-1]
    mime_types = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
        "gif": "image/gif"
    }
    return mime_types.get(ext, "image/png")


def build_prompt(component_catalog: list) -> str:
    """Build the prompt for component matching."""
    catalog_text = "\n".join([f"- {name}" for name in component_catalog])
    
    return f"""You are a UI component matching expert. Analyze the uploaded image and find the most similar component from this catalog:

COMPONENT CATALOG:
{catalog_text}

INSTRUCTIONS:
1. Analyze the visual elements, layout, colors, and UI patterns in the uploaded image
2. Match it to the MOST SIMILAR component from the catalog above
3. If no good match exists, say "NO_MATCH"

RESPOND IN THIS EXACT FORMAT:
MATCH: [exact component name from catalog or NO_MATCH]
CONFIDENCE: [HIGH/MEDIUM/LOW]
REASONING: [brief explanation of why this matches]

IMPORTANT: The MATCH must be an EXACT name from the catalog above, or NO_MATCH."""


def call_github(image_path: str, prompt: str) -> Tuple[str, str]:
    """Call GitHub Models API for image analysis using OpenAI-compatible endpoint."""
    from openai import OpenAI
    
    client = OpenAI(
        base_url="https://models.inference.ai.azure.com",
        api_key=os.getenv("GITHUB_TOKEN")
    )
    
    image_data = encode_image_base64(image_path)
    mime_type = get_image_mime_type(image_path)
    
    response = client.chat.completions.create(
        model="gpt-4o",  # GitHub Models supports gpt-4o
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{image_data}"
                        }
                    }
                ]
            }
        ],
        max_tokens=500
    )
    
    return response.choices[0].message.content, PROVIDER_GITHUB


def call_gemini(image_path: str, prompt: str) -> Tuple[str, str]:
    """Call Google Gemini API for image analysis."""
    import google.generativeai as genai
    
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    model = genai.GenerativeModel("gemini-2.0-flash")
    
    # Load image
    image_data = encode_image_base64(image_path)
    mime_type = get_image_mime_type(image_path)
    
    response = model.generate_content([
        prompt,
        {"mime_type": mime_type, "data": image_data}
    ])
    
    return response.text, PROVIDER_GEMINI


def call_openai(image_path: str, prompt: str) -> Tuple[str, str]:
    """Call OpenAI API for image analysis."""
    from openai import OpenAI
    
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    image_data = encode_image_base64(image_path)
    mime_type = get_image_mime_type(image_path)
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{image_data}"
                        }
                    }
                ]
            }
        ],
        max_tokens=500
    )
    
    return response.choices[0].message.content, PROVIDER_OPENAI


def call_anthropic(image_path: str, prompt: str) -> Tuple[str, str]:
    """Call Anthropic API for image analysis."""
    import anthropic
    
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    
    image_data = encode_image_base64(image_path)
    mime_type = get_image_mime_type(image_path)
    
    response = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=500,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime_type,
                            "data": image_data
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]
    )
    
    return response.content[0].text, PROVIDER_ANTHROPIC


def analyze_image_with_llm(image_path: str, component_catalog: list) -> dict:
    """
    Analyze image using LLM with automatic provider fallback.
    
    Returns:
        dict with keys: match, confidence, reasoning, provider, error
    """
    prompt = build_prompt(component_catalog)
    available = get_available_providers()
    
    if not available:
        return {
            "match": None,
            "confidence": None,
            "reasoning": None,
            "provider": None,
            "error": "No LLM API keys configured. Set GITHUB_TOKEN, GOOGLE_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY."
        }
    
    # Provider call functions
    provider_functions = {
        PROVIDER_GITHUB: call_github,
        PROVIDER_GEMINI: call_gemini,
        PROVIDER_OPENAI: call_openai,
        PROVIDER_ANTHROPIC: call_anthropic
    }
    
    last_error = None
    
    # Try each available provider in order
    for provider in PROVIDER_ORDER:
        if provider not in available:
            continue
            
        try:
            print(f"[LLM] Trying provider: {provider}")
            response_text, used_provider = provider_functions[provider](image_path, prompt)
            
            # Parse response
            result = parse_llm_response(response_text, component_catalog)
            result["provider"] = used_provider
            result["error"] = None
            
            print(f"[LLM] Success with {used_provider}: {result['match']}")
            return result
            
        except Exception as e:
            import traceback
            last_error = str(e)
            print(f"[LLM] Provider {provider} failed: {last_error}")
            print(f"[LLM] Full traceback:")
            traceback.print_exc()
            continue
    
    # All providers failed
    return {
        "match": None,
        "confidence": None,
        "reasoning": None,
        "provider": None,
        "error": f"All LLM providers failed. Last error: {last_error}"
    }


def parse_llm_response(response_text: str, component_catalog: list) -> dict:
    """Parse LLM response to extract match, confidence, and reasoning."""
    lines = response_text.strip().split("\n")
    
    match = None
    confidence = None
    reasoning = None
    
    for line in lines:
        line_upper = line.upper()
        if line_upper.startswith("MATCH:"):
            match = line.split(":", 1)[1].strip()
            if match.upper() == "NO_MATCH":
                match = None
        elif line_upper.startswith("CONFIDENCE:"):
            confidence = line.split(":", 1)[1].strip().upper()
        elif line_upper.startswith("REASONING:"):
            reasoning = line.split(":", 1)[1].strip()
    
    # Validate match is in catalog
    if match and match not in component_catalog:
        # Try fuzzy match
        match_lower = match.lower()
        for comp in component_catalog:
            if comp.lower() == match_lower or match_lower in comp.lower():
                match = comp
                break
        else:
            # No match found in catalog
            reasoning = f"LLM suggested '{match}' but not found in catalog. {reasoning or ''}"
            match = None
    
    return {
        "match": match,
        "confidence": confidence,
        "reasoning": reasoning
    }
