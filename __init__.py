"""ComfyUI custom nodes wrapping minimax-h3-mlx for Apple Silicon MLX inference."""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Optional

import mlx.core as mx
import numpy as np
import torch
from PIL import Image
from typing_extensions import override

import folder_paths
from comfy_api.latest import ComfyExtension, io
from minimax_h3_mlx import text_encoder as _minimax_text_encoder
from minimax_h3_mlx.block_cache import BlockCacheConfig
from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline
from mlx_vlm.models.qwen3_vl.language import LanguageModel as _Qwen3VLLanguageModel
from mlx_vlm.models.qwen3_vl.qwen3_vl import masked_scatter as _mlx_vlm_masked_scatter


def _patch_text_encoder_vision_encode() -> None:
    """Fix upstream minimax_h3_mlx mx.where broadcast failure when image tokens < sequence length."""

    if getattr(_minimax_text_encoder.MiniMaxH3TextEncoder.encode, "_comfy_masked_scatter_patched", False):
        return

    def _encode_with_masked_scatter(self, prompt: str, images: list | None = None):
        input_ids, token_tags, vision_inputs = self.build_request(prompt, images)

        inputs_embeds = None
        visual_pos_masks = None
        deepstack_embeds = None
        grid_thw = None

        if vision_inputs is not None:
            if self.vision is None:
                raise ValueError("This encoder was built with `load_vision=False`; it cannot take images.")
            pixel_values, grid_np = vision_inputs
            grid_thw = mx.array(grid_np.astype(np.int32))
            hidden, deepstack_embeds = self.vision(
                mx.array(pixel_values).astype(self.dtype), grid_thw, output_hidden_states=True
            )
            inputs_embeds = self.language.embed_tokens(input_ids)
            image_mask = input_ids == self.image_token_id
            inputs_embeds = _mlx_vlm_masked_scatter(
                inputs_embeds,
                mx.broadcast_to(image_mask[..., None], inputs_embeds.shape),
                hidden.astype(inputs_embeds.dtype),
            )
            visual_pos_masks = image_mask

        position_ids, _ = _Qwen3VLLanguageModel.get_rope_index(
            self, input_ids, image_grid_thw=grid_thw, video_grid_thw=None, attention_mask=None
        )

        hidden_states = self._hidden_states(
            input_ids,
            position_ids,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_embeds,
        )
        mx.eval(hidden_states)
        return hidden_states, token_tags

    _encode_with_masked_scatter._comfy_masked_scatter_patched = True
    _minimax_text_encoder.MiniMaxH3TextEncoder.encode = _encode_with_masked_scatter


_patch_text_encoder_vision_encode()

MinimaxH3PipelineType = io.Custom("MINIMAX_H3_MLX_PIPELINE")

_PIPELINE_CACHE: dict[str, object] = {
    "key": None,
    "pipeline": None,
}


def _resolve_model_path(raw_path: str, env_var: str, *, allow_empty: bool = False) -> Optional[Path]:
    value = (raw_path or "").strip() or os.environ.get(env_var, "").strip()
    if not value:
        if allow_empty:
            return None
        raise ValueError(f"Missing required path (set input or {env_var}).")

    candidate = Path(value)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Path does not exist: {resolved}")
        return resolved

    models_root = Path(folder_paths.models_dir).resolve()
    search_bases = [
        Path(p).resolve() for p in folder_paths.get_folder_paths("diffusers")
    ] + [
        Path(p).resolve() for p in folder_paths.get_folder_paths("loras")
    ] + [models_root]

    for base in search_bases:
        joined = (base / candidate).resolve()
        if os.path.commonpath([str(base), str(joined)]) != str(base):
            raise ValueError(f"Relative path escapes model directory: {value!r}")
        if joined.exists():
            return joined

    raise FileNotFoundError(
        f"Could not find {value!r} under {models_root} (or diffusers/loras folders)."
    )


def _tensor_to_pil_rgb(image_tensor: torch.Tensor) -> Image.Image:
    frame = image_tensor[0, ..., :3].detach().cpu().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()
    return Image.fromarray(frame, mode="RGB")


class MiniMaxH3MLXLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3MLXLoader",
            display_name="MiniMax H3 MLX Loader",
            category="loaders/minimax_mlx",
            description="Load MiniMax-H3 on Apple Silicon using minimax-h3-mlx (caches the pipeline in memory across runs).",
            inputs=[
                io.String.Input(
                    "checkpoint_dir",
                    default="MiniMax-H3/FL2VA",
                    tooltip="FL2VA directory (relative to models/ or models/diffusers/, or an absolute path; falls back to MINIMAX_H3_CHECKPOINT).",
                ),
                io.String.Input(
                    "transformer_dir",
                    default="",
                    tooltip="Optional alternate/quantized DiT directory (e.g. MiniMax-H3-MLX-Argus-Calibrated-INT8). Leave blank for <checkpoint_dir>/transformer.",
                ),
                io.String.Input(
                    "text_encoder_dir",
                    default="",
                    tooltip="Optional text encoder directory. Leave blank for <checkpoint_dir>/text_encoder.",
                ),
                io.String.Input(
                    "turbo_lora_path",
                    default="",
                    tooltip="Optional Turbo LoRA safetensors file or native MLX adapter directory.",
                ),
                io.Float.Input(
                    "turbo_lora_alpha",
                    default=0.0,
                    min=0.0,
                    max=1024.0,
                    step=1.0,
                    tooltip="Legacy PEFT LoRA alpha; 0 reads metadata automatically.",
                ),
                io.Float.Input(
                    "turbo_lora_scale",
                    default=1.0,
                    min=0.0,
                    max=4.0,
                    step=0.05,
                ),
                io.Boolean.Input(
                    "load_vision",
                    default=True,
                    tooltip="Load Qwen3-VL vision tower so first_frame/last_frame images can be used.",
                ),
                io.Boolean.Input(
                    "stream_blocks",
                    default=False,
                    tooltip="Stream DiT blocks lazily instead of loading all blocks upfront. Note: Turbo LoRA also uses QuantizedBlockProvider with stream_block_group_size.",
                ),
                io.Int.Input(
                    "stream_block_group_size",
                    default=50,
                    min=1,
                    max=50,
                    tooltip="Blocks kept resident per group when streaming (50 keeps all 50 blocks resident when RAM allows).",
                ),
                io.Float.Input(
                    "sigma_shift_video",
                    default=0.0,
                    min=0.0,
                    max=30.0,
                    step=0.5,
                    tooltip="0 uses model_index default (12.0). LightX2V 768p Turbo uses 6.0.",
                ),
                io.Float.Input(
                    "sigma_shift_audio",
                    default=0.0,
                    min=0.0,
                    max=30.0,
                    step=0.5,
                    tooltip="0 uses model_index default (3.0).",
                ),
            ],
            outputs=[MinimaxH3PipelineType.Output(display_name="pipeline")],
        )

    @classmethod
    def execute(
        cls,
        checkpoint_dir: str,
        transformer_dir: str,
        text_encoder_dir: str,
        turbo_lora_path: str,
        turbo_lora_alpha: float,
        turbo_lora_scale: float,
        load_vision: bool,
        stream_blocks: bool,
        stream_block_group_size: int,
        sigma_shift_video: float,
        sigma_shift_audio: float,
    ) -> io.NodeOutput:
        ckpt_path = _resolve_model_path(checkpoint_dir, "MINIMAX_H3_CHECKPOINT")
        dit_path = _resolve_model_path(transformer_dir, "MINIMAX_H3_TRANSFORMER", allow_empty=True)
        te_path = _resolve_model_path(text_encoder_dir, "MINIMAX_H3_TEXT_ENCODER", allow_empty=True)
        lora_path = _resolve_model_path(turbo_lora_path, "MINIMAX_H3_TURBO_LORA", allow_empty=True)

        alpha = None if turbo_lora_alpha <= 0 else float(turbo_lora_alpha)
        v_shift = None if sigma_shift_video <= 0 else float(sigma_shift_video)
        a_shift = None if sigma_shift_audio <= 0 else float(sigma_shift_audio)

        cache_key = (
            str(ckpt_path),
            str(dit_path) if dit_path else None,
            str(te_path) if te_path else None,
            str(lora_path) if lora_path else None,
            alpha,
            float(turbo_lora_scale),
            bool(load_vision),
            bool(stream_blocks),
            int(stream_block_group_size),
            v_shift,
            a_shift,
        )

        if _PIPELINE_CACHE["key"] != cache_key or _PIPELINE_CACHE["pipeline"] is None:
            _PIPELINE_CACHE["pipeline"] = None
            _PIPELINE_CACHE["key"] = None
            gc.collect()
            clear_cache = getattr(mx, "clear_cache", None)
            if clear_cache is not None:
                clear_cache()

            pipeline = MiniMaxH3Pipeline.from_pretrained(
                ckpt_path,
                transformer_dir=dit_path,
                load_vision=bool(load_vision),
                stream_blocks=bool(stream_blocks),
                low_memory=False,
                text_encoder_dir=te_path,
                turbo_lora_path=lora_path,
                turbo_lora_alpha=alpha,
                turbo_lora_scale=float(turbo_lora_scale),
                sigma_shift_video=v_shift,
                sigma_shift_audio=a_shift,
                stream_block_group_size=int(stream_block_group_size),
            )
            _PIPELINE_CACHE["key"] = cache_key
            _PIPELINE_CACHE["pipeline"] = pipeline

        return io.NodeOutput(_PIPELINE_CACHE["pipeline"])


class MiniMaxH3MLXGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MiniMaxH3MLXGenerate",
            display_name="MiniMax H3 MLX Generate",
            category="sampling/video/minimax_mlx",
            description="Generate joint video + stereo audio using minimax-h3-mlx on Apple Silicon.",
            inputs=[
                MinimaxH3PipelineType.Input("pipeline"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Float.Input("duration_seconds", default=5.0, min=0.5, max=15.0, step=0.5),
                io.Int.Input(
                    "steps",
                    default=5,
                    min=2,
                    max=50,
                    tooltip="Sigma grid points; denoiser forwards = steps - 1 (5 -> 4 NFE for Turbo).",
                ),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF),
                io.Int.Input(
                    "width",
                    default=1344,
                    min=0,
                    max=4096,
                    step=32,
                    tooltip="Multiple of 32. Set width or height to 0 to resolve from aspect ratio.",
                ),
                io.Int.Input(
                    "height",
                    default=768,
                    min=0,
                    max=4096,
                    step=32,
                    tooltip="Multiple of 32. Set width or height to 0 to resolve from aspect ratio.",
                ),
                io.Int.Input("aspect_width", default=16, min=1, max=16),
                io.Int.Input("aspect_height", default=9, min=1, max=16),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
                io.Boolean.Input(
                    "keep_adaln",
                    default=True,
                    tooltip="Keep AdaLN projections in memory so cached pipeline can change steps or T2V/I2V across API calls.",
                ),
                io.Boolean.Input(
                    "block_cache",
                    default=False,
                    tooltip="Reuse trailing-block residuals on eligible steps for faster generation.",
                ),
                io.Float.Input("block_cache_threshold", default=0.12, min=0.0, max=1.0, step=0.01),
                io.Float.Input("block_cache_depth", default=0.75, min=0.0, max=0.99, step=0.05),
                io.Int.Input("block_cache_max_consecutive", default=2, min=0, max=10),
                io.Boolean.Input("cache_text_conditioning", default=False),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
                io.Audio.Output(display_name="audio"),
                io.Float.Output(display_name="fps"),
            ],
        )

    @classmethod
    def execute(
        cls,
        pipeline: MiniMaxH3Pipeline,
        prompt: str,
        duration_seconds: float,
        steps: int,
        seed: int,
        width: int,
        height: int,
        aspect_width: int,
        aspect_height: int,
        first_frame: Optional[torch.Tensor] = None,
        last_frame: Optional[torch.Tensor] = None,
        keep_adaln: bool = True,
        block_cache: bool = False,
        block_cache_threshold: float = 0.12,
        block_cache_depth: float = 0.75,
        block_cache_max_consecutive: int = 2,
        cache_text_conditioning: bool = False,
    ) -> io.NodeOutput:
        images: list[Image.Image] = []
        anchors: list[str] = []
        if first_frame is not None:
            images.append(_tensor_to_pil_rgb(first_frame))
            anchors.append("first")
        if last_frame is not None:
            images.append(_tensor_to_pil_rgb(last_frame))
            anchors.append("last")

        if images and getattr(pipeline.text_encoder, "vision", None) is None:
            raise ValueError(
                "Keyframe images were provided, but the pipeline was loaded with load_vision=False."
            )

        resolved_width = None if width <= 0 or height <= 0 else int(width)
        resolved_height = None if width <= 0 or height <= 0 else int(height)

        block_cache_cfg = (
            BlockCacheConfig(
                sigma_threshold=float(block_cache_threshold),
                max_consecutive=int(block_cache_max_consecutive),
                cache_depth=float(block_cache_depth),
            )
            if block_cache
            else None
        )

        result = pipeline(
            prompt,
            duration_seconds=float(duration_seconds),
            aspect=(int(aspect_width), int(aspect_height)),
            num_inference_steps=int(steps),
            seed=int(seed),
            images=images or None,
            keyframe_anchors=tuple(anchors),
            height=resolved_height,
            width=resolved_width,
            drop_adaln=not keep_adaln,
            block_cache_config=block_cache_cfg,
            cache_text_conditioning=bool(cache_text_conditioning),
        )

        images_tensor = torch.from_numpy(np.ascontiguousarray(result.video)).to(dtype=torch.float32).div_(255.0)
        audio_dict = {
            "waveform": torch.from_numpy(np.ascontiguousarray(result.audio)).unsqueeze(0).to(dtype=torch.float32),
            "sample_rate": int(result.sample_rate),
        }
        return io.NodeOutput(images_tensor, audio_dict, float(result.fps))


class MiniMaxH3MLXExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            MiniMaxH3MLXLoader,
            MiniMaxH3MLXGenerate,
        ]


async def comfy_entrypoint() -> MiniMaxH3MLXExtension:
    return MiniMaxH3MLXExtension()
