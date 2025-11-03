import torch
import gradio as gr
from diffusers import FluxPipeline

# --------------------------
# Load FLUX.1 Model
# --------------------------
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    torch_dtype=torch.bfloat16
)
pipe.enable_model_cpu_offload()

PROMPTS = {
    "Ultra Realistic Portrait": """ultra-realistic close-up portrait of A BEAUTIFUL WOMAN, natural skin texture, detailed facial features, soft cinematic lighting, 85mm lens, f/1.4 aperture, shallow depth of field, reflective eyes, smooth bokeh background, 8K render, professional studio photography""",

    "Futuristic Cyberpunk City": """futuristic cyberpunk cityscape at NIGHT, glowing NEON SIGNS, FLYING CARS, wet reflective streets, dense fog, moody cinematic lighting, highly detailed architecture, global illumination, octane render, Unreal Engine 5 quality, atmospheric depth""",

    "Natural Landscape": """peaceful natural landscape with A CALM LAKE surrounded by TALL PINE TREES, soft MORNING FOG, GOLDEN HOUR SUNLIGHT, god rays piercing through mist, hyper-realistic 8K HDR photography, rule of thirds composition, serene atmosphere""",

    "Architecture & Interior": """photorealistic MODERN MINIMALIST LIVING ROOM, large FLOOR-TO-CEILING GLASS WINDOWS, soft ambient sunlight, clean interior design, highly detailed materials, global illumination, ambient occlusion, 4K architectural visualization, natural shadows""",

    "Abstract Tech Visualization": """futuristic abstract representation of ARTIFICIAL INTELLIGENCE, glowing NEURAL NETWORKS, ENERGY FLOW LINES, bioluminescent particles, symmetrical digital structure, high-contrast gradients, cinematic lighting, colorful tech aesthetic, trending on ArtStation""",

    "Fantasy Concept Art": """epic fantasy scene of A MASSIVE DRAGON soaring above A MEDIEVAL CITY under STORMY SKIES, dramatic god rays, volumetric fog, intense cinematic lighting, ultra-detailed fantasy architecture, digital painting style, concept art masterpiece, ArtStation trending""",

    "Anime Illustration": """in the style of a hand-drawn anime frame, Studio Ghibli-inspired, soft pastel colors, clean and subtle line art, warm ambient lighting, calm and peaceful atmosphere, slice of life aesthetic, watercolor texture, highly detailed background""",

    "Product & Industrial Design": """futuristic SPORTS CAR DESIGN CONCEPT on a REFLECTIVE STUDIO FLOOR, sleek metallic surfaces, high-gloss materials, dramatic side lighting, photorealistic product visualization, octane render, 8K resolution, industrial design showcase""",

    "Minimalist Poster Design": """minimalist poster design featuring BALANCED GEOMETRIC SHAPES in SOFT PASTEL TONES, clean vector layout, strong negative space, Bauhaus-inspired composition, high-contrast color blocking, modern flat design aesthetic""",

    "Emotional Cinematic Photography": """cinematic photograph of A LONELY MAN walking alone on A RAINY NIGHT, wet reflective streets, shallow depth of field, moody lighting, bokeh city lights, desaturated tones, dramatic atmosphere, emotionally evocative composition""",

    "Surreal Dreamscape": """surreal dreamlike landscape with FLOATING ISLANDS, GIANT MOONS, GLOWING WATERFALLS, soft pastel sky, ethereal lighting, fantastical elements, hyper-detailed concept art, imaginative composition, digital painting style""",

    "Historical Painting Style": """renaissance-style oil painting of A ROYAL BANQUET, rich fabrics, candlelight ambiance, detailed facial expressions, baroque interior, realistic brushstroke textures, dramatic chiaroscuro lighting, historically accurate attire""",

    "Sci-Fi Mecha Design": """highly detailed sci-fi MECHA ROBOT standing in A FUTURISTIC HANGAR, metallic textures, mechanical joints, glowing lights, cinematic perspective, dynamic pose, industrial background, concept art quality, trending on ArtStation""",

    "Food Photography": """top-down shot of A GOURMET DISH on A RUSTIC WOODEN TABLE, natural window light, shallow depth of field, vibrant ingredients, realistic textures, styled plating, high-end food photography aesthetic, 8K resolution""",

    "Children's Book Illustration": """whimsical children's book illustration of A BEAR AND A RABBIT having tea in A FOREST, warm watercolor style, hand-drawn textures, soft pastel colors, magical storytelling vibe, cute expressive characters, cozy atmosphere"""
}


# --------------------------
# Image Generation Function
# --------------------------
def generate_image(prompt, height, width, steps, scale):
    image = pipe(
        prompt,
        height=int(height),
        width=int(width),
        guidance_scale=scale,
        num_inference_steps=int(steps),
        max_sequence_length=512,
        generator=torch.Generator("cpu").manual_seed(0)
    ).images[0]
    return image

# --------------------------
# Gradio UI
# --------------------------
with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown("## 🧠 FLUX.1 Text-to-Image Generator with Optimized Prompt Library")

    with gr.Row():
        # ---- Left: Generation Controls ----
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="Input Prompt",
                placeholder="e.g. a cat driving a car on the highway, photorealistic, high detail"
            )
            height = gr.Slider(256, 2048, value=512, step=64, label="Image Height (px)")
            width = gr.Slider(256, 2048, value=512, step=64, label="Image Width (px)")
            steps = gr.Slider(10, 100, value=50, step=1, label="Sampling Steps")
            scale = gr.Slider(1.0, 10.0, value=3.5, step=0.1, label="Guidance Scale")
            run_btn = gr.Button("🚀 Generate Image")

        # ---- Right: Output Image ----
        with gr.Column(scale=2):
            output_image = gr.Image(label="Generated Image", type="pil")

    # ---- Second Row: Prompt Library ----
    gr.Markdown("### 🎨 Optimized Prompt Library (Click to Copy)")
    with gr.Row():
        with gr.Column(scale=1):
            prompt_selector = gr.Radio(
                label="Prompt Categories",
                choices=list(PROMPTS.keys()),
                value="Ultra Realistic Portrait"
            )
        with gr.Column(scale=2):
            prompt_display = gr.Textbox(
                label="Optimized Prompt (Copy & Modify)",
                lines=5,
                interactive=False
            )

    # ---- Logic ----
    def show_prompt(category):
        return PROMPTS.get(category, "Select a prompt category.")

    prompt_selector.change(fn=show_prompt, inputs=prompt_selector, outputs=prompt_display)
    run_btn.click(fn=generate_image, inputs=[prompt, height, width, steps, scale], outputs=output_image)

    gr.Markdown("""
    **Usage Tips:**
    - Select a prompt from the library and copy it to the text box above.
    - Adjust height/width or steps for quality and performance.
    - Use 768x768 for balance, or 1280x720 for cinematic 16:9 scenes.
    - `enable_model_cpu_offload()` saves VRAM; switch to `.to("cuda")` for full GPU use.
    """)

app.launch(server_name="0.0.0.0", server_port=7860)
