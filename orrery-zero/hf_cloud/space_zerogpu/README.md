---
title: Orrery-Zero Studio
emoji: 🔭
colorFrom: indigo
colorTo: slate
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: mit
suggested_hardware: zero-a10g
short_description: Orrery-v3 / Orrery-Zero Studio with Boundary Deliberation and Line Critic tree search
---

# Orrery-Zero Studio (ZeroGPU Space)

Interactive Hugging Face Space template showcasing **Orrery-v3 / Orrery-Zero** inference via `OrreryForCausalLM.generate_v3(...)` with **BoundaryDeliberationLoop** and **LineExecutionCritic** statement-level tree search (loaded with the in-package classes; `trust_remote_code` is never enabled).

## Hugging Face Pro 8x ZeroGPU Quota

- **Hardware target (`suggested_hardware: zero-a10g`):** On Hugging Face Pro, ZeroGPU Spaces receive **8x the free daily ZeroGPU quota** plus priority scheduling without billing a dedicated hourly GPU when idle.
- **On-demand GPU lease (`@spaces.GPU(duration=90)`):** `app.py` allocates a ZeroGPU slice only for the duration of an active `generate_v3` call (up to 90 seconds per request) and releases it immediately afterward.
- **Lazy checkpoint loading:** Nothing is downloaded at import or Space boot unless a request is submitted (or `ORRERY_MODEL_ID` is configured in the UI/environment).

## Deploying to Hugging Face Spaces

1. Create a Gradio Space on Hugging Face targeting `zero-a10g` hardware (available with HF Pro).
2. Upload `README.md`, `requirements.txt`, and `app.py` from `orrery-zero/hf_cloud/space_zerogpu/` to the root of your Space repository. Copy `orrery/document_prompts.py` and `orrery/formats.py` into an `orrery/` subdirectory of the Space so checkpoint prompts use the training document format.
3. Optional Space configuration:
   - Set **Variable** `ORRERY_MODEL_ID` to your packaged Hub repo (e.g., `your-user/orrery-zero-1b-v3`), and optionally `ORRERY_ALLOWED_REPO_IDS` (comma separated) for further repos. Only allowlisted Hub repo IDs (or local paths) load; others are refused. Optional `ORRERY_MODEL_REVISION` pins the Hub revision.
   - If your checkpoint repo is private, add `HF_TOKEN` as a **Space Secret** (never commit tokens into files).
4. Ensure your uploaded model repo includes self-contained `configuration_orrery.py`, `modeling_orrery.py`, `delta_core.py`, `v3_core.py`, and optional `fused_deltanet.py` (enforced by `orrery/push_to_hf.py`).
