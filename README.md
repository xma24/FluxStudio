# FluxStudio
FluxStudio: FLUX.1 Text-to-Image Generator with Prompt Library

## 🧩 Project Overview

This project provides a **Gradio-based web interface** for text-to-image generation using **FLUX.1-dev**, an advanced open-source diffusion model.
It combines **real-time image generation** with a built-in **prompt library** of professionally optimized templates for various visual styles.

## 🖼️ Interface Preview
![FluxStudio Screenshot](assets/fluxstudio_app.jpg)

---

## 🚀 Features

* 🖼️ **Text-to-Image Generation** powered by FLUX.1-dev (`diffusers`).
* 🎨 **Optimized Prompt Library** – curated, ready-to-copy prompts for realism, sci-fi, anime, architecture, and more.
* ⚙️ **Adjustable Parameters**:

  * Image size (height, width)
  * Number of inference steps
  * Guidance scale (controls text-image alignment)
* 💾 **Automatic VRAM optimization** using `enable_model_cpu_offload()`
* 🌈 **Modern UI** built with Gradio, supporting live preview and editing.

---

## 🧠 Installation & Environment

### 1️⃣ Requirements

* Python ≥ 3.10
* CUDA-compatible GPU (≥ 12GB VRAM recommended)
* Installed system dependencies for PyTorch and CUDA

### 2️⃣ Install dependencies

```bash
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install diffusers==0.31.0 transformers==4.57.1 accelerate==1.11.0 gradio==5.49.1 gradio_client==1.13.3 safetensors==0.6.2 sentencepiece==0.2.1 protobuf==6.33.0
```

*(Optional for better performance)*

```bash
pip install xformers flash-attn==2.3.6 --no-build-isolation
```

### ⚙️ Hugging Face Authentication (if needed)

If the model is gated (requires authentication), log in first:

```bash
huggingface-cli login
```

Then rerun the app — `diffusers` will use your cached token automatically.

---

## ⚙️ Usage

### 1️⃣ Run the app

Save your script (e.g., `fluxstudio_app.py`) and execute:

```bash
python fluxstudio_app.py
```

### 2️⃣ Access the interface

Open in your browser:

```
http://localhost:7860
```

---

## 🧩 UI Overview

| Section            | Description                                         |
| ------------------ | --------------------------------------------------- |
| **Prompt Input**   | Type or paste your own text prompt                  |
| **Height / Width** | Control output resolution (e.g., 768×768, 1280×720) |
| **Sampling Steps** | Higher = more detail (default 50)                   |
| **Guidance Scale** | Controls adherence to text prompt (default 3.5)     |
| **Prompt Library** | Click to copy professionally designed prompts       |
| **Image Output**   | Displays generated result                           |

---

## 🎨 Example Prompts

Here are some of the optimized prompts included in the built-in library:

| Category                     | Example Prompt                                                                                                                             |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| **Ultra Realistic Portrait** | `ultra-realistic close-up portrait of a beautiful woman, cinematic lighting, 85mm lens, f/1.4 aperture, shallow depth of field, 8K render` |
| **Cyberpunk City**           | `futuristic cyberpunk cityscape at night, neon lights, flying cars, cinematic atmosphere, octane render`                                   |
| **Fantasy Concept Art**      | `a massive dragon flying over a medieval city, epic lighting, volumetric fog, artstation trending`                                         |
| **Anime Illustration**       | `Studio Ghibli-style anime frame, pastel colors, clean line art, soft ambient lighting`                                                    |
| **Product Design**           | `futuristic sports car concept, reflective studio floor, octane render, 8K resolution`                                                     |
| **Emotional Photography**    | `a lonely man walking in the rain, cinematic lighting, bokeh lights, desaturated tones`                                                    |

---

## 💡 Tips for Best Results

* Use **768×768** for balanced quality/speed.
* Use **1280×720 (16:9)** for cinematic framing.
* Reduce `num_inference_steps` (e.g., 25) for faster iteration.
* Increase `guidance_scale` (4.0–5.0) for stronger text adherence.
* Always use **bfloat16** or **float16** precision for GPU efficiency.

---

## 🧩 Acknowledgments

* **Black Forest Labs** – for releasing FLUX.1
* **Hugging Face Diffusers** – for the core inference framework
* **Gradio** – for the simple yet powerful web interface

