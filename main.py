from flask import Flask, render_template, send_file, request
import torch
from diffusers import StableDiffusionPipeline
from diffusers import StableDiffusionPipeline, DDIMScheduler
from transformers import *
from torch import autocast
from compel import Compel
import json
import os
import re
import base64
from io import BytesIO


#Download model
# Set your HuggingFace token in the environment: export HF_TOKEN=hf_...
HUGGINGFACE_TOKEN = os.environ.get("HF_TOKEN")
SENTIMENT_MODEL= AutoModelForSequenceClassification.from_pretrained("DevBeom/dbert_Beomsang", use_auth_token = HUGGINGFACE_TOKEN)
TOKENIZER  = AutoTokenizer.from_pretrained("DevBeom/dbert_Beomsang", use_auth_token = HUGGINGFACE_TOKEN)
DIFFUSOR_MODEL = "DevBeom/stable-diffusion-class4"
STATEMENT = "This image was generated from AI based on your diary"          


# Initialize the DDIM scheduler and diffusion pipeline
scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False, set_alpha_to_one=False)
pipe = StableDiffusionPipeline.from_pretrained(DIFFUSOR_MODEL, scheduler=scheduler, safety_checker=None, torch_dtype=torch.float16).to("cuda")

# Compel turns "(phrase)1.9" into real prompt weights (diffusers alone ignores that syntax)
compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder)


def escape_for_compel(text):
  # Keep the diary text literal: compel would treat (), quotes and word+ as weighting syntax
  text = re.sub(r'([()"\\])', r'\\\1', text)
  return text.replace("+", " plus ")


# Start flask app and set to ngrok
app = Flask(__name__, template_folder='.') # period is because default templates folder is /templates

@app.route('/')
def initial():
  return render_template('/static/index.html')

@app.route('/submit-prompt', methods=['POST'])
def generate_image():
  diary = request.form.get('sentiment-input','')
  type_of_art = request.form.get('type-input', '')
  class_labels = ['negative', 'positive']
  SENTIMENT_MODEL.config.id2label = class_labels
  sentiment_model = pipeline('sentiment-analysis', model = SENTIMENT_MODEL, tokenizer = TOKENIZER)
  result = sentiment_model(diary)[0]
  sentiment_weight = ""

  # Analyze the sentiment of the diary entry
  result = sentiment_model(diary)[0]
  score = 1 + result["score"]
  label = result["label"]
# Define weights for the sentiment and type of art
  if label == "negative" and type_of_art == "landscape":
      sentiment_weight = f", (NegSenLan){score:.1f}"
  elif label == "positive" and type_of_art == "landscape":
      sentiment_weight = f", (I have positive feeling today){score:.1f}"
  elif label == "negative" and type_of_art == "portrait":
      sentiment_weight = f", (NegSenPor){score:.1f}"
  elif label == "positive" and type_of_art == "portrait":
      sentiment_weight = f", (PosSenPor){score:.1f}"
  else:
      sentiment_weight = ""
  
  print_sentiment = "I have " + result['label'] + " feeling today score: {:.2f}".format(100* + result['score'])

# Define negative prompts for the image generation
  NEGATIVE_PROMPT = "ugly, tiling, poorly drawn hands, poorly drawn feet, poorly drawn face, out of frame, mutation, mutated, extra limbs, extra legs, extra arms, disfigured, deformed, cross-eye, body out of frame, blurry, bad art, bad anatomy, blurred, text, Typography,watermark, grainy"
  
  prompt = escape_for_compel(diary) + sentiment_weight + "," + type_of_art
  # Encoding both together pads them to the same length
  prompt_embeds, negative_prompt_embeds = compel([prompt, NEGATIVE_PROMPT]).chunk(2)
  with autocast("cuda"), torch.inference_mode():
    images = pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            height=512,
            width=512,
            num_images_per_prompt=1,
            num_inference_steps=50,
            guidance_scale=7.5,
            generator=None
    ).images 
  
  for img in images:
      buffered = BytesIO()
      img.save(buffered, format="PNG")
      img_str = base64.b64encode(buffered.getvalue())
      b = "data:image/png;base64," + str(img_str)[2:-1]

  return render_template('/static/index.html', generated_image=b, print_sentiment = print_sentiment, statement=STATEMENT, diary=diary)
app.run(host='0.0.0.0', port=5000)
