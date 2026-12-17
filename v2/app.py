"""AI Visual Diary v2: diary sentiment -> Z-Image Turbo image.

The original v1 (../main.py) put the sentiment score into the prompt as a
token weight on a fine-tuned Stable Diffusion 1.5 model. Z-Image Turbo reads
prompts with an LLM text encoder, so prompt weights don't apply. Instead, each
(sentiment, art type) pair has its own LoRA, and the classifier's confidence
sets how strongly that LoRA is applied.

Until the LoRAs are trained (see README.md), the app describes the mood
in words in the prompt instead, so it runs end to end out of the box.
"""

import base64
import os
import threading
from io import BytesIO
from pathlib import Path

from flask import Flask, render_template, request

HERE = Path(__file__).resolve().parent

SENTIMENT_REPO = os.environ.get("SENTIMENT_MODEL", "DevBeom/dbert_Beomsang")
IMAGE_REPO = "Tongyi-MAI/Z-Image-Turbo"
LORA_DIR = Path(os.environ.get("LORA_DIR", HERE / "loras"))
# LoRA scale used when the classifier is 100% sure; lower confidence scales down from here.
MAX_LORA_SCALE = float(os.environ.get("MAX_LORA_SCALE", "1.0"))
IMAGE_SIZE = 1024
STATEMENT = "This image was generated from AI based on your diary"

# One style per (sentiment, art type), like the four classes v1 was trained on.
# "lora" is both the LoRA file name (loras/<lora>.safetensors) and its trigger word.
STYLES = {
    ("negative", "landscape"): {
        "lora": "neg_landscape",
        "mood": "gloomy, melancholic atmosphere with muted, cold colours",
    },
    ("positive", "landscape"): {
        "lora": "pos_landscape",
        "mood": "bright, hopeful atmosphere with warm sunlight",
    },
    ("negative", "portrait"): {
        "lora": "neg_portrait",
        "mood": "sombre mood with shadowy, desaturated lighting",
    },
    ("positive", "portrait"): {
        "lora": "pos_portrait",
        "mood": "joyful mood with soft, warm lighting",
    },
}
ART_TYPES = ("landscape", "portrait")


def emotion_strength(score):
    """Map binary-classifier confidence (0.5..1.0) to style strength (0..1).

    A 50/50 guess means the diary has no clear mood, so no style is applied.
    """
    return max(0.0, min(1.0, (score - 0.5) * 2))


def describe_intensity(strength):
    if strength < 1 / 3:
        return "a faint"
    if strength < 2 / 3:
        return "a clear"
    return "a strong"


def build_prompt(diary, art_type, style, strength, use_lora):
    parts = [diary.strip(), f"Depicted as a {art_type} artwork."]
    if use_lora:
        parts.append(style["lora"])
    elif strength > 0:
        parts.append(f"The image has {describe_intensity(strength)} {style['mood']}.")
    return " ".join(parts)


def image_to_data_url(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffered.getvalue()).decode()


def create_app(classifier, image_pipe, loras):
    """Build the Flask app around already-loaded models.

    classifier: transformers sentiment pipeline returning negative/positive labels.
    image_pipe: ZImagePipeline (or anything with the same call/LoRA interface).
    loras: names of LoRA adapters already loaded into image_pipe.
    """
    app = Flask(__name__)
    # LoRA selection is global pipeline state, so one generation at a time.
    generate_lock = threading.Lock()

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/submit-prompt", methods=["POST"])
    def generate_image():
        diary = request.form.get("sentiment-input", "").strip()
        art_type = request.form.get("type-input", "landscape")
        if art_type not in ART_TYPES:
            art_type = "landscape"
        if not diary:
            return render_template("index.html", error="Please write something in your diary first.")

        result = classifier(diary, truncation=True)[0]
        label, score = result["label"], result["score"]
        strength = emotion_strength(score)
        style = STYLES[(label, art_type)]
        use_lora = style["lora"] in loras and strength > 0
        prompt = build_prompt(diary, art_type, style, strength, use_lora)

        with generate_lock:
            if use_lora:
                image_pipe.enable_lora()
                image_pipe.set_adapters([style["lora"]], adapter_weights=[MAX_LORA_SCALE * strength])
            elif loras:
                image_pipe.disable_lora()
            image = image_pipe(
                prompt=prompt,
                height=IMAGE_SIZE,
                width=IMAGE_SIZE,
                num_inference_steps=9,  # 8 transformer passes, per the model card
                guidance_scale=0.0,  # Turbo is distilled: no CFG, so no negative prompt either
            ).images[0]

        print_sentiment = f"I have {label} feeling today score: {100 * score:.2f}"
        return render_template(
            "index.html",
            generated_image=image_to_data_url(image),
            print_sentiment=print_sentiment,
            statement=STATEMENT,
            diary=diary,
        )

    return app


def load_models():
    import torch
    from diffusers import ZImagePipeline
    from transformers import pipeline

    token = os.environ.get("HF_TOKEN")
    classifier = pipeline("sentiment-analysis", model=SENTIMENT_REPO, token=token)
    classifier.model.config.id2label = {0: "negative", 1: "positive"}

    image_pipe = ZImagePipeline.from_pretrained(IMAGE_REPO, torch_dtype=torch.bfloat16)
    image_pipe.to("cuda")

    loras = set()
    for style in STYLES.values():
        path = LORA_DIR / f"{style['lora']}.safetensors"
        if path.exists():
            image_pipe.load_lora_weights(str(LORA_DIR), weight_name=path.name, adapter_name=style["lora"])
            loras.add(style["lora"])
    print(f"Loaded LoRAs: {sorted(loras) or 'none (using mood text in the prompt)'}")
    return classifier, image_pipe, loras


if __name__ == "__main__":
    app = create_app(*load_models())
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
