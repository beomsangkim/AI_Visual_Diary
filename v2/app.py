"""AI Visual Diary v2: diary emotions -> Z-Image Turbo image.

The original v1 (../main.py) classified a diary as positive or negative and put
that score into the prompt as a token weight on a fine-tuned Stable Diffusion
1.5 model. v2 reads 28 emotions with a GoEmotions classifier, groups them into
seven moods, and blends up to two moods into the image. Each mood has its own
LoRA on Z-Image Turbo, applied as strongly as the mood shows in the diary.

Until the LoRAs are trained (see README.md), the app describes the moods
in words in the prompt instead, so it runs end to end out of the box.
"""

import base64
import os
import re
import threading
from io import BytesIO
from pathlib import Path

from flask import Flask, render_template, request

HERE = Path(__file__).resolve().parent

EMOTION_REPO = os.environ.get("EMOTION_MODEL", "SamLowe/roberta-base-go_emotions")
IMAGE_REPO = "Tongyi-MAI/Z-Image-Turbo"
LORA_DIR = Path(os.environ.get("LORA_DIR", HERE / "loras"))
# LoRA scale for a mood at full strength.
MAX_LORA_SCALE = float(os.environ.get("MAX_LORA_SCALE", "1.0"))
# A mood scoring below this is ignored. Plain "went to the store" diaries top out near 0.08.
MIN_MOOD_SCORE = float(os.environ.get("MIN_MOOD_SCORE", "0.15"))
# A mood scoring at or above this is applied at full strength.
FULL_MOOD_SCORE = 0.5
MAX_MOODS = 2
IMAGE_SIZE = 1024
ART_TYPES = ("landscape", "portrait")
STATEMENT = "Painted by AI from your diary."

# The 27 GoEmotions emotions (plus "neutral", which maps to no mood) grouped into
# moods that look different in a picture. The mood name is also the LoRA file
# name (loras/mood_<name>.safetensors) and its trigger word.
MOODS = {
    "joy": {
        "emotions": ["joy", "amusement", "excitement", "pride"],
        "look": "joyful, playful energy with bright, vivid colours",
    },
    "warmth": {
        "emotions": ["love", "caring", "gratitude", "admiration", "approval", "desire"],
        "look": "warm, tender feeling with soft golden light",
    },
    "hope": {
        "emotions": ["optimism", "relief"],
        "look": "calm, hopeful feeling with gentle morning light",
    },
    "sadness": {
        "emotions": ["sadness", "grief", "disappointment", "remorse"],
        "look": "melancholic, lonely feeling with muted blue-grey tones",
    },
    "anger": {
        "emotions": ["anger", "annoyance", "disapproval", "disgust"],
        "look": "tense, stormy feeling with harsh reds and deep shadows",
    },
    "anxiety": {
        "emotions": ["fear", "nervousness", "embarrassment"],
        "look": "uneasy, anxious feeling with dim, foggy light",
    },
    "wonder": {
        "emotions": ["surprise", "curiosity", "confusion", "realization"],
        "look": "dreamlike, curious feeling with surreal, luminous details",
    },
}


def lora_name(mood):
    return f"mood_{mood}"


def split_sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def group_into_moods(emotion_scores):
    """[{label, score}, ...] for one text -> {mood: score}, a mood scoring as its strongest emotion."""
    scores = {e["label"]: e["score"] for e in emotion_scores}
    return {mood: max(scores.get(e, 0.0) for e in m["emotions"]) for mood, m in MOODS.items()}


def score_moods(classifier, diary):
    """Score each mood for the whole diary.

    The whole diary read at once catches its overall tone, but a mixed day
    ("failed my exam... then laughed with a friend") tilts to one mood, and a
    long diary is cut off at the model's 512 tokens. Read sentence by sentence,
    each mood's average over the emotional sentences catches the mix and the
    whole length; sentences the model reads as neutral are left out so filler
    doesn't water a mood down. Each mood takes the higher of the two.
    """
    sentences = split_sentences(diary)
    whole, *per_sentence = classifier([diary] + sentences, truncation=True)
    whole = group_into_moods(whole)
    emotional = [group_into_moods(s) for s in per_sentence if max(s, key=lambda e: e["score"])["label"] != "neutral"]
    if not emotional:
        return whole
    return {mood: max(whole[mood], sum(s[mood] for s in emotional) / len(emotional)) for mood in MOODS}


def pick_moods(mood_scores):
    """The strongest moods above MIN_MOOD_SCORE, as [(mood, score)], strongest first."""
    ranked = sorted(mood_scores.items(), key=lambda item: item[1], reverse=True)
    return [(mood, score) for mood, score in ranked[:MAX_MOODS] if score >= MIN_MOOD_SCORE]


def mood_strength(score):
    return min(1.0, score / FULL_MOOD_SCORE)


def describe_intensity(strength):
    if strength < 1 / 3:
        return "a faint"
    if strength < 2 / 3:
        return "a clear"
    return "a strong"


def build_prompt(diary, art_type, moods, loras):
    """moods: [(mood, strength)]. Moods with a LoRA get its trigger word; the rest are described.

    The style comes before the diary: Z-Image reads at most 512 prompt tokens,
    so a long diary gets cut off at its end rather than losing the mood.
    """
    parts = [f"A {art_type} artwork."]
    parts += [lora_name(mood) for mood, _ in moods if lora_name(mood) in loras]
    described = [
        f"{describe_intensity(strength)} {MOODS[mood]['look']}"
        for mood, strength in moods
        if lora_name(mood) not in loras
    ]
    if described:
        parts.append("The image has " + " and ".join(described) + ".")
    parts.append("It shows this diary entry: " + diary.strip())
    return " ".join(parts)


def describe_moods(picked):
    """Plain-text summary, used as the image's alt text."""
    if not picked:
        return "AI painting of your diary, with no strong mood"
    return "AI painting of your diary, mood: " + ", ".join(f"{mood} {100 * score:.0f}%" for mood, score in picked)


def image_to_data_url(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffered.getvalue()).decode()


def create_app(classifier, image_pipe, loras):
    """Build the Flask app around already-loaded models.

    classifier: transformers text-classification pipeline with top_k=None (all emotion scores).
    image_pipe: ZImagePipeline (or anything with the same call/LoRA interface).
    loras: names of LoRA adapters already loaded into image_pipe.
    """
    app = Flask(__name__)
    # LoRA selection is global pipeline state, so one generation at a time.
    generate_lock = threading.Lock()

    @app.route("/")
    def index():
        return render_template("index.html", moods=MOODS, art_type="landscape")

    @app.route("/submit-prompt", methods=["POST"])
    def generate_image():
        diary = request.form.get("sentiment-input", "").strip()
        art_type = request.form.get("type-input", "landscape")
        if art_type not in ART_TYPES:
            art_type = "landscape"
        if not diary:
            return render_template(
                "index.html", moods=MOODS, art_type=art_type, error="Write a few sentences about your day first."
            )

        picked = pick_moods(score_moods(classifier, diary))
        moods = [(mood, mood_strength(score)) for mood, score in picked]
        prompt = build_prompt(diary, art_type, moods, loras)
        active = [(lora_name(mood), MAX_LORA_SCALE * strength) for mood, strength in moods if lora_name(mood) in loras]

        with generate_lock:
            if active:
                image_pipe.enable_lora()
                image_pipe.set_adapters([n for n, _ in active], adapter_weights=[w for _, w in active])
            elif loras:
                image_pipe.disable_lora()
            image = image_pipe(
                prompt=prompt,
                height=IMAGE_SIZE,
                width=IMAGE_SIZE,
                num_inference_steps=9,  # 8 transformer passes, per the model card
                guidance_scale=0.0,  # Turbo is distilled: no CFG, so no negative prompt either
            ).images[0]

        return render_template(
            "index.html",
            generated_image=image_to_data_url(image),
            image_alt=describe_moods(picked),
            picked=[{"name": mood, "percent": round(100 * score)} for mood, score in picked],
            moods=MOODS,
            art_type=art_type,
            statement=STATEMENT,
            diary=diary,
        )

    return app


def load_models():
    import torch
    from diffusers import ZImagePipeline
    from transformers import pipeline

    classifier = pipeline("text-classification", model=EMOTION_REPO, top_k=None)

    image_pipe = ZImagePipeline.from_pretrained(IMAGE_REPO, torch_dtype=torch.bfloat16)
    image_pipe.to("cuda")

    loras = set()
    for mood in MOODS:
        path = LORA_DIR / f"{lora_name(mood)}.safetensors"
        if path.exists():
            image_pipe.load_lora_weights(str(LORA_DIR), weight_name=path.name, adapter_name=lora_name(mood))
            loras.add(lora_name(mood))
    print(f"Loaded LoRAs: {sorted(loras) or 'none (describing moods in the prompt)'}")
    return classifier, image_pipe, loras


if __name__ == "__main__":
    app = create_app(*load_models())
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
