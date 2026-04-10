import argparse
import logging
import os
import sys
import time
import warnings

# GGUF CUDA kernels are disabled: the prebuilt Isotr0py/ggml kernel does not
# have a build variant for torch 2.10+cu128 (RTX 4090 setup). Diffusers falls
# back to pure-PyTorch dequantization automatically, which works fine.
# To re-enable when a compatible build is available, set this to "true".
os.environ.setdefault("DIFFUSERS_GGUF_CUDA_KERNELS", "false")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import GatedRepoError
from tqdm.contrib.logging import logging_redirect_tqdm

warnings.filterwarnings(
    "ignore",
    message="The `local_dir_use_symlinks` argument is deprecated and ignored in `hf_hub_download`.*",
)

# ---------------------------------------------------------------------------
# Logging setup - TqdmHandler writes via tqdm.write() so progress bars are
# never overwritten by log lines.
# ---------------------------------------------------------------------------
LOG_FMT = "%(asctime)s [%(levelname)s] %(message)s"
LOG_DATE = "%Y-%m-%d %H:%M:%S"


class _TqdmHandler(logging.StreamHandler):
    """StreamHandler that routes through tqdm.write() to avoid bar corruption."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            from tqdm import tqdm

            tqdm.write(self.format(record), file=sys.stdout)
            self.flush()
        except Exception:
            self.handleError(record)


logging.basicConfig(
    level=logging.INFO,
    format=LOG_FMT,
    datefmt=LOG_DATE,
    handlers=[
        _TqdmHandler(),
        logging.FileHandler("generate.log", encoding="utf-8"),
    ],
)
# Silence noisy third-party HTTP loggers that clutter the output
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------
BASE_MODEL_ID = "black-forest-labs/FLUX.1-dev"
GGUF_REPO = "city96/FLUX.1-dev-gguf"
GGUF_FILE = "flux1-dev-Q8_0.gguf"
GGUF_URL = f"https://huggingface.co/{GGUF_REPO}/blob/main/{GGUF_FILE}"
LORA_REPO = "enhanceaiteam/Flux-uncensored-v2"
LORA_FILE = "lora.safetensors"

BASE_REQUIRED_FILES = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "text_encoder_2/config.json",
    "text_encoder_2/model-00001-of-00002.safetensors",
    "text_encoder_2/model-00002-of-00002.safetensors",
    "text_encoder_2/model.safetensors.index.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "tokenizer_2/special_tokens_map.json",
    "tokenizer_2/spiece.model",
    "tokenizer_2/tokenizer.json",
    "tokenizer_2/tokenizer_config.json",
    "transformer/config.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]

DOWNLOAD_RETRIES = 3
RETRY_DELAY_SECONDS = 5

# NOTE: LoRA + GGUF compatibility
# -----------------------------------------------------------------------------
# Diffusers GGUF quantization replaces Linear layers with custom dequant
# wrappers (uint8 weights, dequantized to bfloat16 at runtime).
# diffusers' load_lora_weights() patches those same layers at the Python level,
# so LoRA hooks are applied *after* dequantization - this is expected to work.
#
# If you hit errors like "expected dtype float16 but got uint8" during LoRA
# loading, fall back to NF4 quantization (bitsandbytes) instead:
#   from diffusers import BitsAndBytesConfig
#   nf4_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
#                                   bnb_4bit_compute_dtype=torch.bfloat16)
#   transformer = FluxTransformer2DModel.from_pretrained(
#       BASE_MODEL_ID, subfolder="transformer",
#       quantization_config=nf4_config, torch_dtype=torch.bfloat16)
# -----------------------------------------------------------------------------


def _hf_transfer_enabled() -> bool:
    try:
        import hf_transfer  # noqa: F401
    except Exception:
        return False

    return os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "").lower() in {
        "1",
        "true",
        "yes",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FLUX.1-dev GGUF Q8_0 with optional LoRA."
    )
    parser.add_argument(
        "--prefetch-only",
        action="store_true",
        help="Download and cache all required model files, then exit.",
    )
    parser.add_argument(
        "--show-cache-only",
        action="store_true",
        help="Print cache status for required files, then exit.",
    )
    parser.add_argument(
        "--skip-lora",
        action="store_true",
        help="Run the base GGUF FLUX pipeline without loading the LoRA.",
    )
    return parser.parse_args()


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024

    return f"{size:.1f} TB"


def log_cache_status() -> None:
    entries = [(BASE_MODEL_ID, filename) for filename in BASE_REQUIRED_FILES]
    entries.append((GGUF_REPO, GGUF_FILE))

    cached = 0
    for repo_id, filename in entries:
        cached_path = try_to_load_from_cache(
            repo_id=repo_id, filename=filename, repo_type="model"
        )
        if isinstance(cached_path, str) and os.path.exists(cached_path):
            cached += 1
            log.info(
                "[cache] ok   %s/%s (%s)",
                repo_id,
                filename,
                format_size(os.path.getsize(cached_path)),
            )
        else:
            log.info("[cache] miss %s/%s", repo_id, filename)

    log.info("Cache summary: %d/%d required files present.", cached, len(entries))


def load_diffusers_classes():
    try:
        from diffusers import (
            FluxPipeline,
            FluxTransformer2DModel,
            GGUFQuantizationConfig,
        )

        return FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
    except Exception as exc:
        raise RuntimeError(
            "Your diffusers installation is incomplete or corrupted. "
            "`--show-cache-only` and `--prefetch-only` can still work, but generation needs a full install. "
            "Reinstall with: `python -m pip install -U --force-reinstall diffusers transformers accelerate gguf`."
        ) from exc


def peft_available() -> bool:
    try:
        import peft  # noqa: F401
    except Exception:
        return False

    return True


def download_file(repo_id: str, filename: str, token: str) -> str:
    last_error = None

    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        try:
            return hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="model",
                token=token,
            )
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            last_error = exc
            if attempt == DOWNLOAD_RETRIES:
                break

            log.warning(
                "Download failed for %s/%s (attempt %d/%d): %s",
                repo_id,
                filename,
                attempt,
                DOWNLOAD_RETRIES,
                exc,
            )
            log.info("Retrying in %d seconds ...", RETRY_DELAY_SECONDS)
            time.sleep(RETRY_DELAY_SECONDS)

    if last_error is None:
        raise RuntimeError(
            f"Download failed for {repo_id}/{filename} without a captured exception"
        )

    raise last_error


def main(args: argparse.Namespace) -> None:
    log.info("GGUF file: %s  (~12.7 GB transformer, ~14 GB VRAM)", GGUF_FILE)
    log.info("hf_transfer: %s", "enabled" if _hf_transfer_enabled() else "disabled")
    log.info("HF Xet downloads: disabled for stability")
    log.info("PEFT backend: %s", "available" if peft_available() else "missing")
    log_cache_status()

    if args.show_cache_only:
        log.info("Cache check complete. Exiting because --show-cache-only was set.")
        return

    # -------------------------------------------------------------------------
    # HuggingFace authentication
    # -------------------------------------------------------------------------
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        log.warning("HF_TOKEN environment variable not set.")
        hf_token = input(
            "Enter your HuggingFace token (https://huggingface.co/settings/tokens): "
        ).strip()
        if not hf_token:
            log.error("No HuggingFace token provided. Exiting.")
            sys.exit(1)

    log.info(
        "Using HuggingFace token from %s.",
        "environment" if os.environ.get("HF_TOKEN") else "prompt",
    )

    # -------------------------------------------------------------------------
    # Cache base files individually so tqdm shows byte progress for each large
    # file instead of a single coarse "Fetching 18 files" counter.
    # -------------------------------------------------------------------------
    log.info("Pre-downloading required FLUX pipeline files one by one ...")
    try:
        for filename in BASE_REQUIRED_FILES:
            log.info("Caching %s", filename)
            download_file(BASE_MODEL_ID, filename, hf_token)
        log.info("Base pipeline files are cached.")
    except GatedRepoError:
        log.error(
            "Access denied (403) for '%s'.\n"
            "  Visit https://huggingface.co/%s, click 'Agree and access repository',\n"
            "  then re-run this script.",
            BASE_MODEL_ID,
            BASE_MODEL_ID,
        )
        sys.exit(1)
    except Exception as e:
        log.exception("Failed while caching base files: %s", e)
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Load GGUF Q8_0 transformer
    # -------------------------------------------------------------------------
    log.info("Loading GGUF Q8_0 transformer ...")
    log.info("First run: downloading ~12.7 GB - subsequent runs use local cache.")
    try:
        log.info("Caching %s/%s", GGUF_REPO, GGUF_FILE)
        gguf_path = download_file(GGUF_REPO, GGUF_FILE, hf_token)
        if args.prefetch_only:
            log.info("Prefetch complete. Exiting because --prefetch-only was set.")
            return
        FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig = (
            load_diffusers_classes()
        )
        transformer = FluxTransformer2DModel.from_single_file(
            gguf_path,
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            config=BASE_MODEL_ID,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            token=hf_token,
        )
        log.info("GGUF transformer loaded.")
    except Exception as e:
        log.exception("Failed to load GGUF transformer: %s", e)
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Build full pipeline (text encoders + VAE from gated base repo)
    # -------------------------------------------------------------------------
    log.info("Loading pipeline components from '%s' ...", BASE_MODEL_ID)
    log.info("Using local cache for base files.")
    try:
        pipeline = FluxPipeline.from_pretrained(
            BASE_MODEL_ID,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to("cuda")
        log.info("Pipeline ready on CUDA.")
    except GatedRepoError:
        log.error(
            "Access denied (403) for '%s'.\n"
            "  Visit https://huggingface.co/%s, click 'Agree and access repository',\n"
            "  then re-run this script.",
            BASE_MODEL_ID,
            BASE_MODEL_ID,
        )
        sys.exit(1)
    except Exception as e:
        log.exception("Failed to build pipeline: %s", e)
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Load LoRA weights
    # -------------------------------------------------------------------------
    if args.skip_lora:
        log.info("Skipping LoRA because --skip-lora was set.")
    else:
        if not peft_available():
            log.error(
                "LoRA loading requires the PEFT backend. Install it with `uv pip install peft`\n"
                "or run this script with --skip-lora to test the base model."
            )
            sys.exit(1)

        log.info("Loading LoRA weights from '%s' ...", LORA_REPO)
        try:
            pipeline.load_lora_weights(LORA_REPO, weight_name=LORA_FILE)
            log.info("LoRA weights loaded.")
        except GatedRepoError:
            log.error(
                "Access denied (403) for '%s'.\n"
                "  Visit https://huggingface.co/%s and accept the license, then re-run.",
                LORA_REPO,
                LORA_REPO,
            )
            sys.exit(1)
        except Exception as e:
            log.exception(
                "Failed to load LoRA weights: %s\n"
                "  If the error mentions dtype mismatch, see the NF4 fallback comment\n"
                "  near the top of this script.",
                e,
            )
            sys.exit(1)

    # -------------------------------------------------------------------------
    # User input
    # -------------------------------------------------------------------------
    prompt = input("\nEnter your image prompt: ").strip()
    if not prompt:
        log.error("No prompt provided. Exiting.")
        sys.exit(1)

    steps_input = input("Number of inference steps [default: 28]: ").strip()
    num_steps = int(steps_input) if steps_input.isdigit() else 28

    guidance_input = input("Guidance scale [default: 3.5]: ").strip()
    try:
        guidance_scale = float(guidance_input) if guidance_input else 3.5
    except ValueError:
        log.warning("Invalid guidance scale input, using default 3.5.")
        guidance_scale = 3.5

    log.info("Prompt        : %s", prompt)
    log.info("Steps         : %d", num_steps)
    log.info("Guidance scale: %.1f", guidance_scale)
    log.info("Resolution    : 1024x1024")

    # -------------------------------------------------------------------------
    # Generate image
    # -------------------------------------------------------------------------
    log.info("Starting image generation ...")
    try:
        with torch.inference_mode():
            image = pipeline(
                prompt,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                height=1024,
                width=1024,
            ).images[0]
        log.info("Image generation complete.")
    except Exception as e:
        log.exception("Image generation failed: %s", e)
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Save and display
    # -------------------------------------------------------------------------
    output_path = "output.png"
    try:
        image.save(output_path)
        log.info("Image saved to: %s", os.path.abspath(output_path))
    except Exception as e:
        log.exception("Failed to save image: %s", e)
        sys.exit(1)

    image.show()


if __name__ == "__main__":
    with logging_redirect_tqdm():
        main(parse_args())
