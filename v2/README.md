# AI Visual Diary v2

An upgrade of the original capstone project (`../main.py`, kept as is).
Write a diary entry, a sentiment model reads its mood, and an image model
paints it, with the mood setting the style.

| | v1 (capstone) | v2 |
|---|---|---|
| Sentiment | DistilBERT `DevBeom/dbert_Beomsang` | same model |
| Image model | Fine-tuned Stable Diffusion 1.5, 512px, 50 steps | [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (6B, Apache 2.0), 1024px, 9 steps |
| How mood is applied | Trained trigger token with a prompt weight | One LoRA per mood; classifier confidence sets the LoRA strength |

## How the mood is applied

The diary is classified as `negative` or `positive`, and the user picks
`landscape` or `portrait`, giving one of four styles (the same four classes
as v1). The classifier's confidence (0.5 to 1.0) becomes a strength from 0 to 1:
a diary that is barely positive gets a faint style, a clearly positive one
gets the full style.

- **With trained LoRAs** in `loras/`, that LoRA is applied at
  `MAX_LORA_SCALE × strength` and its trigger word goes in the prompt.
- **Without LoRAs**, the app still works: it describes the mood in words in
  the prompt instead ("The image has a strong bright, hopeful atmosphere...").
  Z-Image reads prompts with an LLM text encoder, so plain sentences work well.

v1's prompt-weight trick (`(token)1.9`) doesn't carry over: it depends on a
CLIP text encoder, which Z-Image doesn't use.

## Run it

Needs a CUDA GPU with about 16 GB of VRAM.

```bash
cd v2
pip install -r requirements.txt
export HF_TOKEN=hf_...   # only needed if the sentiment model repo is private
python app.py            # http://localhost:5000
```

Settings, all optional, read from the environment:

| Variable | Default | Meaning |
|---|---|---|
| `HF_TOKEN` | none | HuggingFace token |
| `SENTIMENT_MODEL` | `DevBeom/dbert_Beomsang` | Sentiment model repo |
| `LORA_DIR` | `v2/loras` | Where the mood LoRAs are |
| `MAX_LORA_SCALE` | `1.0` | LoRA scale at 100% confidence |
| `PORT` | `5000` | Server port |

## Train the mood LoRAs

Uses [ai-toolkit](https://github.com/ostris/ai-toolkit). Z-Image Turbo is a
distilled model, so the config trains with Ostris's training adapter, which
keeps the LoRA from undoing the distillation. Training needs more GPU memory
than running the app; the config turns on ai-toolkit's 8-bit quantization and
low-VRAM mode to keep that down.

1. Put the images for each style in its own folder, each with a `.txt`
   caption of the same name that describes what is in the image (not the mood):

   ```
   dataset/neg_landscape/001.jpg  dataset/neg_landscape/001.txt
   dataset/pos_landscape/...
   dataset/neg_portrait/...
   dataset/pos_portrait/...
   ```

   The images used to fine-tune v1's `stable-diffusion-class4` are the natural
   starting point. 20 to 50 images per style is plenty for a LoRA.

2. Train all four from the ai-toolkit folder:

   ```bash
   for name in neg_landscape pos_landscape neg_portrait pos_portrait; do
     sed "s/NAME/$name/g" /path/to/v2/train/zimage_turbo_lora.yaml > config/$name.yaml
     python run.py config/$name.yaml
   done
   ```

   Point `folder_path` in the config at wherever your `dataset/` is.

3. Copy each final `output/<name>/<name>.safetensors` into `v2/loras/` and
   restart the app. It prints which LoRAs it loaded.

You can train only some of them: styles without a LoRA fall back to the
mood text.
