# ComfyUI-MiniMax-H3-MLX

ComfyUI custom nodes wrapping [`Argus-AiTeam/minimax-h3-mac`](https://github.com/Argus-AiTeam/minimax-h3-mac) (`minimax_h3_mlx`) for running **MiniMax-H3** joint video + stereo audio generation natively on Apple Silicon via **MLX**.

## Features

- **`MiniMaxH3MLXLoader`**: Loads `MiniMaxH3Pipeline` in MLX (`low_memory=False`), keeps the vision tower enabled for image-to-video (`load_vision=True`), optionally attaches Turbo LoRA adapters, and caches the loaded pipeline in memory across API/workflow runs.
- **`MiniMaxH3MLXGenerate`**: Runs text-to-video+audio (`t2va`) and first/last-frame image-to-video+audio (`fl2va`), returning standard ComfyUI `IMAGE` frames, `AUDIO` (`32000` Hz stereo), and `fps` (`24.0`) ready to connect to `CreateVideo` -> `SaveVideo`.

## Installation

1. Clone into your ComfyUI `custom_nodes` directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ProjectAtlantis-dev/ComfyUI-MiniMax-H3-MLX.git
```

2. Install dependencies into ComfyUI's Python environment (Apple Silicon macOS):

```bash
./venv/bin/pip install -r custom_nodes/ComfyUI-MiniMax-H3-MLX/requirements.txt
```

## Model Setup

Relative paths are resolved under ComfyUI's `models/diffusers/`, `models/loras/`, or `models/` directories (or pass an absolute path, or set `MINIMAX_H3_CHECKPOINT`, `MINIMAX_H3_TRANSFORMER`, `MINIMAX_H3_TEXT_ENCODER`, `MINIMAX_H3_TURBO_LORA`).

### Recommended: Base FL2VA + Argus Calibrated INT8 DiT + Turbo

- `checkpoint_dir`: `MiniMax-H3/FL2VA` (containing `model_index.json`, `tokenizer/`, `processor/`, `text_encoder/`, `video_vae/`, `audio_vae/` from [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3))
- `transformer_dir`: `MiniMax-H3-MLX-Argus-Calibrated-INT8` (from [`water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8`](https://huggingface.co/water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8))
- `turbo_lora_path`:
  - `MiniMax-H3-Turbo-v4-step600-EMA-MLX` (native MLX BF16 adapter from [`water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX`](https://huggingface.co/water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX)), **or**
  - `Minimax-h3-Turbo-v1.0-4step-768p-bf16/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors` (from [`lightx2v/Minimax-h3-Turbo`](https://huggingface.co/lightx2v/Minimax-h3-Turbo); set `sigma_shift_video=6.0`, `sigma_shift_audio=3.0`, `steps=5`)

## Notes

- `minimax_h3_mlx` supports **T2VA** and **FL2VA** (`first_frame` / `last_frame` keyframes). Reference-to-video (`ref2va` / `<Picture i>`) is not supported by `minimax-h3-mlx` and requires ComfyUI's built-in MiniMax-H3 nodes instead.
- Keep `keep_adaln=True` on `MiniMaxH3MLXGenerate` when reusing a cached pipeline across API requests with varying `steps` or switching between T2V and I2V.
- When using a Turbo LoRA, `MiniMaxH3Pipeline` routes through `QuantizedBlockProvider`; `stream_block_group_size=50` keeps all 50 DiT blocks resident in unified memory when RAM permits.

## Credits

- [`Argus-AiTeam/minimax-h3-mac`](https://github.com/Argus-AiTeam/minimax-h3-mac)
- [`PipeNetwork/minimax-h3-mlx`](https://github.com/PipeNetwork/minimax-h3-mlx)
- [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3)
