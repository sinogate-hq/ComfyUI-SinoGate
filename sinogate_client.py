"""SinoGate / 深空渡 (Shenkongdu) HTTP client & media helpers for ComfyUI."""

from __future__ import annotations

import base64
import io
import ipaddress
import json
import os
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse

import numpy as np
import requests
from PIL import Image

OVERSEAS_BASE_URL = "https://api.sinogate.ai/v1"
DOMESTIC_BASE_URL = "https://api.shenkongdu.com/v1"

# Operator-controlled API roots. Workflow widgets must not set these.
OVERSEAS_BASE_URL_ENV = "SINOGATE_BASE_URL"
DOMESTIC_BASE_URL_ENV = "SHENKONGDU_BASE_URL"

# Image bytes may only be downloaded from the gateway's own hosts (and any
# operator-configured API host). Upstream CDNs are not fetched.
SERVICE_IMAGE_HOST_SUFFIXES = (
    "sinogate.ai",
    "shenkongdu.com",
)

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MAX_IMAGE_REDIRECTS = 3

SITE_OPTIONS = [
    "overseas (sinogate.ai · USD)",
    "domestic (shenkongdu.com · CNY)",
]

IMAGE_MODELS = [
    "dola-seedream-5-5-261028",
    "dola-seedream-5-0-pro-260628",
    "dola-seedream-5-0-flash-260915",
    "qwen-image-3.0-pro",
    "qwen-image-3.0",
    "wan2.7-image-pro",
    "wan2.7-image",
    "z-image-turbo",
]

VIDEO_MODELS = [
    "dreamina-seedance-2-0-fast-260128",
    "dreamina-seedance-2-0-mini-260615",
    "wan3.0-video-prime",
    "wan3.0-video",
    "wan2.6-t2v",
]

CHAT_MODELS = [
    "deepseek-v4-1-flash-261017",
    "deepseek-v4-1-flash-economy-261017",
    "deepseek-v4-pro-ga-260813",
    "qwen4-max",
    "qwen3.8-max",
    "qwen3.6-flash",
    "glm-5.4",
    "kimi-k3.1-pro",
    "MiniMax-M3",
]


def is_domestic_site(site: str) -> bool:
    return "domestic" in (site or "").lower() or "shenkongdu" in (site or "").lower()


def _normalize_operator_base_url(raw: str) -> str:
    value = (raw or "").strip().rstrip("/")
    parsed = urlparse(value)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise RuntimeError(
            "Operator API base URL must be an http(s) URL with a hostname. "
            f"Got: {raw!r}"
        )
    if parsed.username or parsed.password:
        raise RuntimeError("Operator API base URL must not include credentials.")
    return value


def resolve_base_url(site: str, custom_base_url: str = "") -> str:
    """Return the API root for *site*.

    ``custom_base_url`` is ignored: a workflow widget must not choose the host
    that receives the environment API key. Operators may override the default
    endpoints with ``SINOGATE_BASE_URL`` or ``SHENKONGDU_BASE_URL``.
    """
    del custom_base_url  # workflow-supplied values are not trusted
    domestic = is_domestic_site(site)
    env_name = DOMESTIC_BASE_URL_ENV if domestic else OVERSEAS_BASE_URL_ENV
    override = os.environ.get(env_name, "").strip()
    if override:
        return _normalize_operator_base_url(override)
    return DOMESTIC_BASE_URL if domestic else OVERSEAS_BASE_URL


def _hostname_is_ip(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def allowed_image_download_hosts(base_url: str = "") -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    extra: List[str] = []
    host = (urlparse(base_url).hostname or "").lower().rstrip(".")
    if host:
        extra.append(host)
    return SERVICE_IMAGE_HOST_SUFFIXES, tuple(extra)


def is_allowed_image_url(
    url: str,
    *,
    host_suffixes: Sequence[str] = SERVICE_IMAGE_HOST_SUFFIXES,
    extra_hosts: Iterable[str] = (),
    allow_http_hosts: Iterable[str] = (),
) -> bool:
    parsed = urlparse(str(url or "").strip())
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return False
    extra = {h.lower().rstrip(".") for h in extra_hosts if h}
    http_ok = {h.lower().rstrip(".") for h in allow_http_hosts if h}
    if parsed.scheme == "https":
        pass
    elif parsed.scheme == "http" and host in http_ok:
        pass
    else:
        return False
    if host in extra:
        return True
    if _hostname_is_ip(host) or host == "localhost" or host.endswith(".localhost"):
        return False
    return any(host == suffix or host.endswith("." + suffix) for suffix in host_suffixes)


def download_generated_image(
    http: requests.Session,
    url: str,
    *,
    base_url: str = "",
    timeout: int = 60,
) -> bytes:
    suffixes, extra_hosts = allowed_image_download_hosts(base_url)
    parsed_base = urlparse(base_url)
    allow_http_hosts = extra_hosts if parsed_base.scheme == "http" else ()
    current = str(url or "").strip()
    for _ in range(_MAX_IMAGE_REDIRECTS + 1):
        if not is_allowed_image_url(
            current,
            host_suffixes=suffixes,
            extra_hosts=extra_hosts,
            allow_http_hosts=allow_http_hosts,
        ):
            raise RuntimeError(
                "Refusing to download a generated image from a host that is not "
                f"operated by SinoGate / Shenkongdu: {current}"
            )
        img_resp = http.get(current, timeout=timeout, allow_redirects=False)
        if img_resp.is_redirect or img_resp.status_code in (301, 302, 303, 307, 308):
            location = img_resp.headers.get("Location")
            if not location:
                raise RuntimeError("Generated image download redirected without a Location header.")
            current = urljoin(current, location)
            continue
        if not img_resp.ok:
            raise RuntimeError(f"Failed to download generated image (HTTP {img_resp.status_code}).")
        return img_resp.content
    raise RuntimeError("Generated image download exceeded the redirect limit.")


def sanitize_job_id(job_id: str) -> str:
    value = str(job_id or "").strip()
    if not _JOB_ID_RE.fullmatch(value) or ".." in value:
        raise RuntimeError("Gateway returned an unsafe video job ID.")
    return value


def sanitize_filename_prefix(prefix: str) -> str:
    safe = "".join(c for c in (prefix or "sinogate_video") if c.isalnum() or c in "-_")
    return safe or "sinogate_video"


def resolve_video_output_path(out_dir: str, filename_prefix: str, job_id: str) -> str:
    safe_id = sanitize_job_id(job_id)
    safe_prefix = sanitize_filename_prefix(filename_prefix)
    directory = os.path.realpath(out_dir)
    os.makedirs(directory, exist_ok=True)
    candidate = os.path.realpath(os.path.join(directory, f"{safe_prefix}_{safe_id}.mp4"))
    try:
        contained = os.path.commonpath([directory, candidate]) == directory
    except ValueError:
        contained = False
    if not contained:
        raise RuntimeError("Refusing to write a video file outside the output folder.")
    return candidate


def resolve_api_key(site: str, explicit_key: str = "") -> str:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    domestic = is_domestic_site(site)
    primary_env = "SHENKONGDU_API_KEY" if domestic else "SINOGATE_API_KEY"
    fallback_env = "SINOGATE_API_KEY" if domestic else "SHENKONGDU_API_KEY"
    key = os.environ.get(primary_env, "").strip() or os.environ.get(fallback_env, "").strip()
    if key:
        return key
    keys_url = "https://shenkongdu.com/app/keys" if domestic else "https://sinogate.ai/app/keys"
    raise RuntimeError(
        f"Missing API key. Pass api_key in the node or set {primary_env}. "
        f"Create one at {keys_url}"
    )


def extract_error_message(resp: requests.Response, domestic: bool) -> str:
    try:
        data = resp.json()
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if data.get("message"):
            return str(data["message"])
    except Exception:
        pass
    credits_url = (
        "https://shenkongdu.com/app/credits" if domestic else "https://sinogate.ai/app/credits"
    )
    if resp.status_code == 429:
        return f"Insufficient credits or rate limited (429). Top up at {credits_url}"
    return f"Gateway HTTP {resp.status_code}: {resp.text[:300]}"


def pil_to_comfy_tensor(images: List[Image.Image]) -> Any:
    """Convert a list of RGB PIL Images into a [B, H, W, 3] float32 tensor (torch if available, else numpy)."""
    if not images:
        raise RuntimeError("No images to convert.")
    target_size = images[0].size
    arrays = []
    for img in images:
        rgb = img.convert("RGB")
        if rgb.size != target_size:
            rgb = rgb.resize(target_size, Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arrays.append(arr)
    batch = np.stack(arrays, axis=0)
    try:
        import torch

        return torch.from_numpy(batch)
    except ImportError:
        return batch


def comfy_tensor_to_data_url(image_tensor: Any) -> str:
    """Convert the first frame of a ComfyUI IMAGE tensor ([B, H, W, C] float32 0..1) into a PNG data URL."""
    arr = image_tensor
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr)
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_images(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    size: str = "1024x1024",
    count: int = 1,
    domestic: bool = False,
    session: Optional[requests.Session] = None,
    timeout: int = 180,
) -> Tuple[List[Image.Image], List[str]]:
    http = session or requests.Session()
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "n": max(1, min(4, int(count))),
        # Prefer inline bytes so the node does not have to fetch upstream CDN URLs.
        "response_format": "b64_json",
    }
    if size:
        payload["size"] = size

    resp = http.post(
        f"{base_url.rstrip('/')}/images/generations",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=timeout,
    )
    if not resp.ok:
        raise RuntimeError(extract_error_message(resp, domestic))

    body = resp.json()
    items = body.get("data") or []
    if not items:
        raise RuntimeError("Gateway returned no images.")

    pil_images: List[Image.Image] = []
    urls: List[str] = []
    for item in items:
        if item.get("b64_json"):
            raw = base64.b64decode(item["b64_json"])
            pil_images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        elif item.get("url"):
            url = str(item["url"])
            urls.append(url)
            raw = download_generated_image(http, url, base_url=base_url, timeout=60)
            pil_images.append(Image.open(io.BytesIO(raw)).convert("RGB"))

    if not pil_images:
        raise RuntimeError("Gateway returned empty image payloads.")
    return pil_images, urls


def generate_video(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    duration: int = 5,
    resolution: str = "720p",
    ratio: str = "16:9",
    reference_image_data_url: Optional[str] = None,
    poll_interval_seconds: float = 5.0,
    max_wait_seconds: float = 420.0,
    domestic: bool = False,
    session: Optional[requests.Session] = None,
) -> Tuple[bytes, str]:
    http = session or requests.Session()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "duration": int(duration),
        "resolution": resolution,
        "ratio": ratio,
    }
    if reference_image_data_url:
        payload["image"] = reference_image_data_url

    submit_resp = http.post(
        f"{base_url.rstrip('/')}/videos",
        headers=headers,
        json=payload,
        timeout=60,
    )
    if not submit_resp.ok:
        raise RuntimeError(extract_error_message(submit_resp, domestic))

    job = submit_resp.json()
    job_id = sanitize_job_id(str(job.get("id") or "").strip())
    if not job_id:
        raise RuntimeError("Gateway did not return a video job ID.")

    status = str(job.get("status") or "queued")
    deadline = time.monotonic() + float(max_wait_seconds)
    while status in ("queued", "running", "in_progress"):
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Video job {job_id} timed out after {int(max_wait_seconds)}s (last status: {status})."
            )
        time.sleep(max(0.01, float(poll_interval_seconds)))
        poll_resp = http.get(
            f"{base_url.rstrip('/')}/videos/{job_id}",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        if not poll_resp.ok:
            raise RuntimeError(extract_error_message(poll_resp, domestic))
        polled = poll_resp.json()
        status = str(polled.get("status") or "running")
        if status in ("failed", "expired"):
            err = polled.get("error")
            msg = err.get("message") if isinstance(err, dict) else (str(err) if err else f"Video job {job_id} {status}")
            raise RuntimeError(msg)

    if status not in ("succeeded", "completed"):
        raise RuntimeError(f"Unexpected video job status '{status}' for job {job_id}.")

    content_resp = http.get(
        f"{base_url.rstrip('/')}/videos/{job_id}/content",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=120,
    )
    if not content_resp.ok:
        raise RuntimeError(extract_error_message(content_resp, domestic))
    return content_resp.content, job_id


def chat_complete(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    reference_image_data_url: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    domestic: bool = False,
    session: Optional[requests.Session] = None,
) -> Tuple[str, str]:
    http = session or requests.Session()
    messages: List[Dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    if reference_image_data_url:
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": reference_image_data_url}},
                ],
            }
        )
    else:
        messages.append({"role": "user", "content": user_prompt})

    resp = http.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        },
        timeout=120,
    )
    if not resp.ok:
        raise RuntimeError(extract_error_message(resp, domestic))

    body = resp.json()
    choices = body.get("choices") or []
    msg = (choices[0].get("message") if choices else {}) or {}
    content = str(msg.get("content") or "").strip()
    reasoning = str(msg.get("reasoning_content") or "").strip()
    return content, reasoning
