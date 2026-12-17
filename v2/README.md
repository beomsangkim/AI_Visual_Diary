# AI Visual Diary v2

An upgrade of the original capstone project (`../main.py`, kept as is).
Write a diary entry (in English), an emotion model reads its moods, and an
image model paints it, with the moods setting the style.

| | v1 (capstone) | v2 |
|---|---|---|
| Emotion | DistilBERT `DevBeom/dbert_Beomsang`, positive / negative | [GoEmotions RoBERTa](https://huggingface.co/SamLowe/roberta-base-go_emotions) (MIT), 28 emotions grouped into 7 moods |
| Image model | Fine-tuned Stable Diffusion 1.5, 512px, 50 steps | [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (6B, Apache 2.0), 1024px, 9 steps |
| How mood is applied | Trained trigger token with a prompt weight | Up to two mood LoRAs, each as strong as the mood is in the diary |

## How the moods are applied

The classifier scores 28 emotions. They are grouped into seven moods that look
different in a picture (`MOODS` in `app.py`):

| Mood | Emotions |
|---|---|
| joy | joy, amusement, excitement, pride |
| warmth | love, caring, gratitude, admiration, approval, desire |
| hope | optimism, relief |
| sadness | sadness, grief, disappointment, remorse |
| anger | anger, annoyance, disapproval, disgust |
| anxiety | fear, nervousness, embarrassment |
| wonder | surprise, curiosity, confusion, realization |

`neutral` maps to no mood. A diary with no mood above 15% gets no style.

Each mood is scored twice, and the higher score counts:

- **Whole diary at once:** catches the overall tone of the entry.
- **Sentence by sentence, averaged over the emotional sentences:** keeps a
  mixed day ("failed my exam... then laughed with a friend") from tilting to
  one mood, and reads past the model's 512-token limit on long entries.

The top two moods are kept. A score of 50% or more is full strength.

- **With trained LoRAs** in `loras/`, each mood's LoRA is applied at
  `MAX_LORA_SCALE × strength`, and its trigger word goes in the prompt.
  Two moods blend as two LoRAs.
- **Without LoRAs**, the app still works: it describes the mood in words in
  the prompt instead ("The image has a strong melancholic, lonely feeling...").
  Z-Image reads prompts with an LLM text encoder, so plain sentences work well.

The style goes at the start of the prompt and the diary after it. Z-Image
reads at most 512 prompt tokens, so a long diary loses its end, not its mood.

v1's prompt-weight trick (`(token)1.9`) doesn't carry over: it depends on a
CLIP text encoder, which Z-Image doesn't use.

## Run it

Needs a CUDA GPU with about 16 GB of VRAM.

```bash
cd v2
pip install -r requirements.txt
python app.py            # http://localhost:5000
```

Settings, all optional, read from the environment:

| Variable | Default | Meaning |
|---|---|---|
| `EMOTION_MODEL` | `SamLowe/roberta-base-go_emotions` | Emotion classifier repo |
| `MIN_MOOD_SCORE` | `0.15` | Moods below this are ignored |
| `LORA_DIR` | `v2/loras` | Where the mood LoRAs are |
| `MAX_LORA_SCALE` | `1.0` | LoRA scale for a mood at full strength |
| `PORT` | `5000` | Server port |

## Train the mood LoRAs

Uses [ai-toolkit](https://github.com/ostris/ai-toolkit). Z-Image Turbo is a
distilled model, so the config trains with Ostris's training adapter, which
keeps the LoRA from undoing the distillation. Training needs more GPU memory
than running the app; the config turns on ai-toolkit's 8-bit quantization and
low-VRAM mode to keep that down.

1. Put the images for each mood in its own folder, each with a `.txt`
   caption of the same name that describes what is in the image (not the mood):

   ```
   dataset/mood_joy/001.jpg  dataset/mood_joy/001.txt
   dataset/mood_warmth/...
   dataset/mood_sadness/...
   ...
   ```

   Mix landscapes and portraits in each folder so the mood's look works for
   both. 20 to 50 images per mood is plenty for a LoRA. v1's positive and
   negative training images can seed the joy and sadness sets.

2. Train them from the ai-toolkit folder:

   ```bash
   for name in mood_joy mood_warmth mood_hope mood_sadness mood_anger mood_anxiety mood_wonder; do
     sed "s/NAME/$name/g" /path/to/v2/train/zimage_turbo_lora.yaml > config/$name.yaml
     python run.py config/$name.yaml
   done
   ```

   Point `folder_path` in the config at wherever your `dataset/` is.

3. Copy each final `output/<name>/<name>.safetensors` into `v2/loras/` and
   restart the app. It prints which LoRAs it loaded.

You can train only some of them: moods without a LoRA fall back to the
mood text.
