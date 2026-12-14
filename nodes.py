"""ComfyUI node definitions for SinoGate / 深空渡 (Shenkongdu)."""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

from .sinogate_client import (
    CHAT_MODELS,
    IMAGE_MODELS,
    SITE_OPTIONS,
    VIDEO_MODELS,
    chat_complete,
    comfy_tensor_to_data_url,
    generate_images,
    generate_video,
    is_domestic_site,
    pil_to_comfy_tensor,
    resolve_api_key,
    resolve_base_url,
)


def _get_output_dir() -> str:
    try:
        import folder_paths  # type: ignore

        return folder_paths.get_output_directory()
    except Exception:
        out_dir = os.path.abspath("output")
        os.makedirs(out_dir, exist_ok=True)
        return out_dir


class SinoGateImageGen:
    CATEGORY = "SinoGate"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "image_urls")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (IMAGE_MODELS, {"default": IMAGE_MODELS[0]}),
                "size": (
                    [
                        "1024x1024",
                        "1792x1024",
                        "1024x1792",
                        "1536x1024",
                        "1024x1536",
                        "2048x2048",
                    ],
                    {"default": "1024x1024"},
                ),
                "count": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1}),
                "site": (SITE_OPTIONS, {"default": SITE_OPTIONS[0]}),
            },
            "optional": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "custom_model": ("STRING", {"default": "", "multiline": False}),
                "custom_base_url": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def generate(
        self,
        prompt: str,
        model: str,
        size: str,
        count: int,
        site: str,
        api_key: str = "",
        custom_model: str = "",
        custom_base_url: str = "",
    ) -> Tuple[Any, str]:
        resolved_model = custom_model.strip() or model
        resolved_key = resolve_api_key(site, api_key)
        base_url = resolve_base_url(site, custom_base_url)
        pil_images, urls = generate_images(
            base_url=base_url,
            api_key=resolved_key,
            model=resolved_model,
            prompt=prompt,
            size=size,
            count=count,
            domestic=is_domestic_site(site),
        )
        tensor = pil_to_comfy_tensor(pil_images)
        return (tensor, "\n".join(urls))


class SinoGateVideoGen:
    CATEGORY = "SinoGate"
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "job_id")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (VIDEO_MODELS, {"default": VIDEO_MODELS[0]}),
                "duration": ("INT", {"default": 5, "min": 2, "max": 15, "step": 1}),
                "resolution": (["720p", "1080p"], {"default": "720p"}),
                "ratio": (["16:9", "9:16", "1:1", "4:3", "3:4"], {"default": "16:9"}),
                "site": (SITE_OPTIONS, {"default": SITE_OPTIONS[0]}),
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "filename_prefix": ("STRING", {"default": "sinogate_video", "multiline": False}),
                "poll_interval_seconds": ("INT", {"default": 5, "min": 2, "max": 30, "step": 1}),
                "max_wait_seconds": ("INT", {"default": 420, "min": 30, "max": 900, "step": 10}),
                "custom_model": ("STRING", {"default": "", "multiline": False}),
                "custom_base_url": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def generate(
        self,
        prompt: str,
        model: str,
        duration: int,
        resolution: str,
        ratio: str,
        site: str,
        reference_image: Any = None,
        api_key: str = "",
        filename_prefix: str = "sinogate_video",
        poll_interval_seconds: int = 5,
        max_wait_seconds: int = 420,
        custom_model: str = "",
        custom_base_url: str = "",
    ) -> Tuple[str, str]:
        resolved_model = custom_model.strip() or model
        resolved_key = resolve_api_key(site, api_key)
        base_url = resolve_base_url(site, custom_base_url)
        ref_data_url = comfy_tensor_to_data_url(reference_image) if reference_image is not None else None

        mp4_bytes, job_id = generate_video(
            base_url=base_url,
            api_key=resolved_key,
            model=resolved_model,
            prompt=prompt,
            duration=duration,
            resolution=resolution,
            ratio=ratio,
            reference_image_data_url=ref_data_url,
            poll_interval_seconds=float(poll_interval_seconds),
            max_wait_seconds=float(max_wait_seconds),
            domestic=is_domestic_site(site),
        )

        out_dir = _get_output_dir()
        os.makedirs(out_dir, exist_ok=True)
        safe_prefix = "".join(c for c in (filename_prefix or "sinogate_video") if c.isalnum() or c in "-_")
        out_path = os.path.join(out_dir, f"{safe_prefix}_{job_id}.mp4")
        with open(out_path, "wb") as f:
            f.write(mp4_bytes)
        return (out_path, job_id)


class SinoGatePromptEnhance:
    CATEGORY = "SinoGate"
    FUNCTION = "enhance"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("enhanced_prompt", "reasoning")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (CHAT_MODELS, {"default": CHAT_MODELS[0]}),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "You are an expert visual prompt engineer for Seedream and Seedance. "
                            "Rewrite the user's idea into a vivid, detailed, production-ready visual prompt. "
                            "Output only the final prompt without explanation."
                        ),
                    },
                ),
                "site": (SITE_OPTIONS, {"default": SITE_OPTIONS[0]}),
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 64}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "custom_model": ("STRING", {"default": "", "multiline": False}),
                "custom_base_url": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def enhance(
        self,
        prompt: str,
        model: str,
        system_prompt: str,
        site: str,
        reference_image: Any = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        api_key: str = "",
        custom_model: str = "",
        custom_base_url: str = "",
    ) -> Tuple[str, str]:
        resolved_model = custom_model.strip() or model
        resolved_key = resolve_api_key(site, api_key)
        base_url = resolve_base_url(site, custom_base_url)
        ref_data_url = comfy_tensor_to_data_url(reference_image) if reference_image is not None else None
        content, reasoning = chat_complete(
            base_url=base_url,
            api_key=resolved_key,
            model=resolved_model,
            system_prompt=system_prompt,
            user_prompt=prompt,
            reference_image_data_url=ref_data_url,
            temperature=temperature,
            max_tokens=max_tokens,
            domestic=is_domestic_site(site),
        )
        return (content, reasoning)


NODE_CLASS_MAPPINGS = {
    "SinoGateImageGen": SinoGateImageGen,
    "SinoGateVideoGen": SinoGateVideoGen,
    "SinoGatePromptEnhance": SinoGatePromptEnhance,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SinoGateImageGen": "SinoGate Image Generate (Seedream · Qwen · Wan)",
    "SinoGateVideoGen": "SinoGate Video Generate (Seedance · Wan)",
    "SinoGatePromptEnhance": "SinoGate LLM Prompt Enhancer (DeepSeek · Qwen)",
}
