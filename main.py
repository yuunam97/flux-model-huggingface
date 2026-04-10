import base64
import html
import logging
import os
import threading
from datetime import datetime
from io import BytesIO
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError
from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from diffusers.pipelines.flux.pipeline_flux import FluxPipeline
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from diffusers.quantizers.quantization_config import GGUFQuantizationConfig

os.environ.setdefault("DIFFUSERS_GGUF_CUDA_KERNELS", "false")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

MODEL_CHOICES = {
    "R-rated": {
        "base_model_id": "black-forest-labs/FLUX.1-dev",
        "repo_id": "city96/FLUX.1-dev-gguf",
        "filename": "flux1-dev-Q8_0.gguf",
        "pipeline_cls": FluxPipeline,
        "transformer_cls": FluxTransformer2DModel,
    },
    "Normal": {
        "base_model_id": "black-forest-labs/FLUX.2-klein-9B",
        "repo_id": "unsloth/FLUX.2-klein-9B-GGUF",
        "filename": "flux-2-klein-9b-Q8_0.gguf",
        "pipeline_cls": Flux2KleinPipeline,
        "transformer_cls": Flux2Transformer2DModel,
    },
}
OUTPUT_DIR = Path("outputs")
APP_CSS = """
#preview-pane {
    min-height: 420px;
}

#preview-pane .preview-shell {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 420px;
    width: 100%;
    overflow: hidden;
    border: 1px solid #d7d8dc;
    border-radius: 20px;
    background: radial-gradient(circle at top, #f8f8fb 0%, #eceef2 100%);
}

#preview-pane .preview-shell img {
    max-width: 100%;
    max-height: 420px;
    object-fit: contain;
    transition: filter 0.2s ease;
}

#preview-pane .preview-shell.is-blurred img {
    filter: blur(22px);
}

#preview-pane .preview-toggle {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 56px;
    height: 56px;
    border: 0;
    border-radius: 999px;
    background: rgba(17, 24, 39, 0.75);
    color: #ffffff;
    cursor: pointer;
    backdrop-filter: blur(6px);
    box-shadow: 0 14px 28px rgba(15, 23, 42, 0.28);
}

#preview-pane .preview-toggle:hover {
    background: rgba(17, 24, 39, 0.88);
}

#preview-pane .preview-toggle svg {
    width: 24px;
    height: 24px;
}

#preview-pane .preview-caption {
    position: absolute;
    right: 14px;
    bottom: 14px;
    padding: 8px 10px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.9);
    color: #111827;
    font-size: 12px;
}

#preview-pane .preview-placeholder {
    padding: 24px;
    color: #4b5563;
    text-align: center;
}
"""

_pipelines = {}
_pipeline_lock = threading.Lock()
_generate_lock = threading.Lock()


def temperature_to_guidance(temperature: float) -> float:
    return round(max(1.0, min(5.5, 6.0 - (temperature * 2.0))), 2)


def random_seed() -> int:
    return torch.seed() % (2**31)


def save_output_image(image) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = OUTPUT_DIR / f"flux-{timestamp}.png"
    image.save(path)
    return path


def empty_preview_html() -> str:
    return (
        '<div class="preview-shell">'
        '<div class="preview-placeholder">Generated image previews appear here with blur enabled by default.</div>'
        "</div>"
    )


def image_preview_html(image, saved_path: Path) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    path_label = html.escape(saved_path.name)
    return (
        '<div class="preview-shell is-blurred">'
        f'<img src="data:image/png;base64,{encoded}" alt="Generated image preview" />'
        '<button class="preview-toggle" type="button" aria-label="Toggle blur" '
        "onclick=\"const shell=this.parentElement; shell.classList.toggle('is-blurred');\">"
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12Z"></path>'
        '<circle cx="12" cy="12" r="3"></circle>'
        "</svg>"
        "</button>"
        f'<div class="preview-caption">Saved as {path_label}</div>'
        "</div>"
    )


def load_pipeline(model_mode: str) -> FluxPipeline:
    if model_mode not in MODEL_CHOICES:
        raise ValueError(f"Unknown model mode: {model_mode}")

    if model_mode in _pipelines:
        return _pipelines[model_mode]

    with _pipeline_lock:
        if model_mode in _pipelines:
            return _pipelines[model_mode]

        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            raise RuntimeError(
                "Set HF_TOKEN before starting the UI, and make sure your account has access to FLUX.1-dev."
            )

        model_config = MODEL_CHOICES[model_mode]

        base_model_id = model_config["base_model_id"]
        pipeline_cls = model_config["pipeline_cls"]
        transformer_cls = model_config["transformer_cls"]

        log.info("Downloading %s transformer if needed...", model_mode)
        gguf_path = hf_hub_download(
            repo_id=model_config["repo_id"],
            filename=model_config["filename"],
            repo_type="model",
            token=token,
        )

        transformer = transformer_cls.from_single_file(
            gguf_path,
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            config=base_model_id,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            token=token,
        )

        log.info("Loading FLUX pipeline for %s...", model_mode)
        pipe = pipeline_cls.from_pretrained(
            base_model_id,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            token=token,
        ).to("cuda")
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()

        _pipelines[model_mode] = pipe
        log.info("%s pipeline ready.", model_mode)
        return _pipelines[model_mode]


def generate_image(
    prompt, history, model_mode, temperature, width, height, steps, seed
):
    history = history or []
    prompt = (prompt or "").strip()

    if not prompt:
        return history, empty_preview_html(), "Enter a prompt before generating."

    actual_seed = int(seed) if int(seed) >= 0 else random_seed()
    guidance_scale = temperature_to_guidance(float(temperature))

    try:
        pipe = load_pipeline(model_mode)
        generator = torch.Generator("cpu").manual_seed(actual_seed)

        with _generate_lock:
            with torch.inference_mode():
                result = pipe(
                    prompt=prompt,
                    height=int(height),
                    width=int(width),
                    num_inference_steps=int(steps),
                    guidance_scale=guidance_scale,
                    max_sequence_length=512,
                    generator=generator,
                )

        images = result.images if hasattr(result, "images") else result[0]
        image = images[0]
        saved_path = save_output_image(image)
        assistant_message = (
            f"Generated {int(width)}x{int(height)} {model_mode} image with seed {actual_seed} "
            f"and saved it to `{saved_path}`."
        )
        updated_history = history + [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": assistant_message},
        ]
        return updated_history, image_preview_html(image, saved_path), str(saved_path)
    except GatedRepoError as exc:
        log.exception("Model access failed: %s", exc)
        updated_history = history + [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": (
                    f"Generation failed: access to the {model_mode} base model is gated. "
                    "Make sure your HF token has been approved for that Hugging Face repo."
                ),
            },
        ]
        return (
            updated_history,
            empty_preview_html(),
            f"Generation failed: access to the {model_mode} base model is gated.",
        )
    except Exception as exc:
        log.exception("Image generation failed: %s", exc)
        updated_history = history + [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"Generation failed: {exc}"},
        ]
        return updated_history, empty_preview_html(), f"Generation failed: {exc}"


def clear_ui():
    return [], empty_preview_html(), ""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="FLUX Studio") as demo:
        gr.Markdown(
            "# FLUX Studio\n"
            "Generate an image from a prompt, preview it in the app, and save it automatically."
        )

        with gr.Row():
            with gr.Column(scale=5):
                chatbot = gr.Chatbot(label="Requests", height=420)
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe the image you want to generate...",
                    lines=4,
                )
                with gr.Row():
                    submit = gr.Button("Generate Image", variant="primary")
                    clear = gr.Button("Clear")

            with gr.Column(scale=4):
                image = gr.HTML(
                    label="Generated Image",
                    value=empty_preview_html(),
                    elem_id="preview-pane",
                )
                saved_path = gr.Textbox(label="Saved File", interactive=False)
                model_mode = gr.Radio(
                    choices=list(MODEL_CHOICES.keys()),
                    value="R-rated",
                    label="Model",
                    info="R-rated uses the existing model. Normal uses flux-2-klein-9b-Q8_0.gguf.",
                )
                temperature = gr.Slider(
                    minimum=0.2,
                    maximum=2.0,
                    value=1.0,
                    step=0.1,
                    label="Temperature",
                    info="Higher values allow looser prompt adherence.",
                )
                steps = gr.Slider(
                    minimum=10,
                    maximum=50,
                    value=28,
                    step=1,
                    label="Inference Steps",
                )
                width = gr.Slider(
                    minimum=512,
                    maximum=1536,
                    value=1024,
                    step=64,
                    label="Width",
                )
                height = gr.Slider(
                    minimum=512,
                    maximum=1536,
                    value=1024,
                    step=64,
                    label="Height",
                )
                seed = gr.Number(
                    value=-1,
                    precision=0,
                    label="Seed (-1 for random)",
                )

        submit.click(
            fn=generate_image,
            inputs=[
                prompt,
                chatbot,
                model_mode,
                temperature,
                width,
                height,
                steps,
                seed,
            ],
            outputs=[chatbot, image, saved_path],
        )
        prompt.submit(
            fn=generate_image,
            inputs=[
                prompt,
                chatbot,
                model_mode,
                temperature,
                width,
                height,
                steps,
                seed,
            ],
            outputs=[chatbot, image, saved_path],
        )
        clear.click(fn=clear_ui, outputs=[chatbot, image, saved_path])

    return demo


def main():
    app = build_app()
    app.queue(default_concurrency_limit=1)
    app.launch(server_name="0.0.0.0", css=APP_CSS)


if __name__ == "__main__":
    main()
