# ComfyUI-SinoGate

Official ComfyUI custom nodes for **[SinoGate](https://sinogate.ai)** (Overseas · USD · Stripe) and **[深空渡 Shenkongdu](https://shenkongdu.com)** (China · CNY · Alipay / WeChat Pay).

Run China's flagship cloud image, video, and LLM models directly inside your ComfyUI workflows through a single API key:

- **SinoGate Image Generate**: `Seedream 5.5` (`dola-seedream-5-5-261028`), `Seedream 5.0 Pro`, `Qwen-Image 3.0 Pro`, `Wan 2.7 Image Pro`, `Z-Image Turbo` → outputs native ComfyUI `IMAGE` tensors.
- **SinoGate Video Generate**: `Seedance 2.0 Fast` (`dreamina-seedance-2-0-fast-260128`), `Seedance 2.0 Mini`, `Wan 3.0 Video Prime`, `Wan 3.0 Video` → supports both Text-to-Video and Image-to-Video (connect any ComfyUI `IMAGE` output as `reference_image`), automatically polls and saves MP4 to ComfyUI's output directory.
- **SinoGate LLM Prompt Enhancer**: `DeepSeek-V4.1-Flash`, `Qwen4-Max`, `GLM-5.4`, `Kimi-K3.1-Pro`, `MiniMax-M3` → turn rough ideas (or reference images via VLM) into rich Seedream/Seedance prompts inside ComfyUI.

## Installation

### Option 1: Git Clone into `custom_nodes`
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/sinogate-hq/ComfyUI-SinoGate.git
cd ComfyUI-SinoGate
pip install -r requirements.txt
```
Restart ComfyUI — search for **`SinoGate`** in the node menu.

### Option 2: ComfyUI Manager
Open **ComfyUI Manager → Install via Git URL** and paste:
```text
https://github.com/sinogate-hq/ComfyUI-SinoGate
```

## API Key Setup

Create an API key at:
- Overseas (SinoGate · USD): [https://sinogate.ai/app/keys](https://sinogate.ai/app/keys)
- Domestic (深空渡 · CNY): [https://shenkongdu.com/app/keys](https://shenkongdu.com/app/keys)

Either paste your `sk-sg-...` key into the node's `api_key` input, or set an environment variable before launching ComfyUI:
```bash
# Overseas
export SINOGATE_API_KEY="sk-sg-..."

# Domestic (深空渡)
export SHENKONGDU_API_KEY="sk-sg-..."
```

The API root is chosen by the node's `site` dropdown (`https://api.sinogate.ai/v1` or `https://api.shenkongdu.com/v1`). Operators who need a private gateway can override those defaults with environment variables; workflow widgets cannot change the host that receives the API key:

```bash
export SINOGATE_BASE_URL="https://api.sinogate.ai/v1"
export SHENKONGDU_BASE_URL="https://api.shenkongdu.com/v1"
```

Generated images are requested as `b64_json`. If the gateway still returns a URL, the node downloads it only from SinoGate / Shenkongdu hosts (or the operator-configured API host).

## License

MIT
