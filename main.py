import os
import base64
import uuid
import logging
import tempfile
import subprocess
import time
from io import BytesIO
from typing import Dict, List, Optional
from datetime import datetime, timedelta

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from fastapi.responses import JSONResponse

import azure.cognitiveservices.speech as speechsdk
from openai import AzureOpenAI

from PIL import Image
from google import genai
from google.genai.types import Image as GenaiImage, GenerateVideosConfig
from google.cloud import storage



load_dotenv(override=True)

log_dir = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"backend_{datetime.now().strftime('%Y%m%d')}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)

logger = logging.getLogger(__name__)
logger.info("=" * 50)
logger.info("Backend server starting...")
logger.info("=" * 50)

AZURE_SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY")
AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION")

AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-07-01-preview")

GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT")
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
GCS_BUCKET = os.getenv("GCS_BUCKET")
OUTPUT_GCS_URI = os.getenv("OUTPUT_GCS_URI")

missing = []
for k, v in {
    "AZURE_SPEECH_KEY": AZURE_SPEECH_KEY,
    "AZURE_SPEECH_REGION": AZURE_SPEECH_REGION,
    "AZURE_OPENAI_KEY": AZURE_OPENAI_KEY,
    "AZURE_OPENAI_ENDPOINT": AZURE_OPENAI_ENDPOINT,
    "AZURE_OPENAI_DEPLOYMENT": AZURE_OPENAI_DEPLOYMENT,
    "GOOGLE_CLOUD_PROJECT": GOOGLE_CLOUD_PROJECT,
    "GOOGLE_CLOUD_LOCATION": GOOGLE_CLOUD_LOCATION,
    "GCS_BUCKET": GCS_BUCKET,
}.items():
    if not v:
        missing.append(k)

if missing:
    raise RuntimeError("Missing in .env or environment: " + ", ".join(missing))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://lingubingu-frontend.vercel.app",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



speech_config = speechsdk.SpeechConfig(subscription=AZURE_SPEECH_KEY, region=AZURE_SPEECH_REGION)
speech_config.speech_synthesis_voice_name = "en-US-AnaNeural"

aoai = AzureOpenAI(
    api_key=AZURE_OPENAI_KEY,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_version=AZURE_OPENAI_API_VERSION,
)

os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
os.environ["GOOGLE_CLOUD_PROJECT"] = GOOGLE_CLOUD_PROJECT
os.environ["GOOGLE_CLOUD_LOCATION"] = GOOGLE_CLOUD_LOCATION

genai_client = genai.Client()
gcs_client = storage.Client(project=GOOGLE_CLOUD_PROJECT)

sessions: Dict[str, List[dict]] = {}

class SpeakRequest(BaseModel):
    text: str

class ChatRequest(BaseModel):
    text: str
    session_id: Optional[str] = None

class TransformDrawingRequest(BaseModel):
    image_base64: str

class TalkingVideoRequest(BaseModel):
    image_base64: str
    prompt: str
    seconds: int = 8

def decode_data_url(data_url: str) -> bytes:
    if "," not in data_url:
        raise HTTPException(status_code=400, detail="Invalid data URL")
    _, b64 = data_url.split(",", 1)
    try:
        return base64.b64decode(b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64")

def bytes_to_data_url_png(b: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(b).decode("utf-8")

def synthesize_wav_base64(text: str) -> str:
    voice = "en-US-AnaNeural"

    ssml = f"""
<speak version="1.0" xml:lang="en-US">
  <voice name="{voice}">
    <prosody rate="+8%" pitch="+18%">
      {text}
    </prosody>
  </voice>
</speak>
""".strip()

    synth = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=None)
    result = synth.speak_ssml_async(ssml).get()

    if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
        raise HTTPException(status_code=500, detail="Speech synthesis failed")

    return base64.b64encode(result.audio_data).decode("utf-8")

def upload_bytes(bucket_name: str, object_name: str, content: bytes, content_type: str) -> str:
    bucket = gcs_client.bucket(bucket_name)
    blob = bucket.blob(object_name)
    blob.upload_from_string(content, content_type=content_type)
    return f"gs://{bucket_name}/{object_name}"

def download_gcs_to_bytes(gs_uri: str) -> bytes:
    if not gs_uri.startswith("gs://"):
        raise HTTPException(status_code=400, detail="Expected gs:// URI")
    _, rest = gs_uri.split("gs://", 1)
    bucket_name, object_name = rest.split("/", 1)
    bucket = gcs_client.bucket(bucket_name)
    blob = bucket.blob(object_name)
    return blob.download_as_bytes()

def gs_to_signed_url(gs_uri: str, expires_minutes: int = 60) -> str:
    if not gs_uri.startswith("gs://"):
        raise HTTPException(status_code=400, detail="Expected gs:// URI")

    rest = gs_uri[len("gs://"):]
    bucket_name, object_name = rest.split("/", 1)

    bucket = gcs_client.bucket(bucket_name)
    blob = bucket.blob(object_name)

    return blob.generate_signed_url(
        version="v4",
        expiration=timedelta(minutes=expires_minutes),
        method="GET",
    )

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/chat")
def chat(req: ChatRequest):
    sid = req.session_id or uuid.uuid4().hex
    history = sessions.get(sid, [])

    system_msg = {
        "role": "system",
        "content": (
            "You are LinguBingu, a friendly voice tutor for kids. "
            "Reply naturally, short and conversational. "
            "Ask one question back when helpful. "
            "Do not repeat the user's words unless needed."
        ),
    }

    messages = [system_msg] + history + [{"role": "user", "content": req.text}]

    try:
        resp = aoai.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            temperature=0.5,
            max_tokens=90,
        )
        reply = (resp.choices[0].message.content or "").strip()
        if not reply:
            raise HTTPException(status_code=500, detail="Empty model reply")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Azure OpenAI error: {str(e)}")

    history.append({"role": "user", "content": req.text})
    history.append({"role": "assistant", "content": reply})
    if len(history) > 12:
        history = history[-12:]
    sessions[sid] = history

    return {"session_id": sid, "reply_text": reply}

@app.post("/listen")
async def listen(audio: UploadFile = File(...)):
    in_suffix = ".webm"
    if audio.filename and "." in audio.filename:
        in_suffix = "." + audio.filename.split(".")[-1].lower()

    tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=in_suffix)
    tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")

    tmp_in_path = tmp_in.name
    tmp_out_path = tmp_out.name

    tmp_in.close()
    tmp_out.close()

    try:
        content = await audio.read()
        with open(tmp_in_path, "wb") as f:
            f.write(content)

        cmd = ["ffmpeg", "-y", "-i", tmp_in_path, "-ac", "1", "-ar", "16000", "-f", "wav", tmp_out_path]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        if p.returncode != 0:
            raise HTTPException(status_code=500, detail="Audio convert failed")

        recog_config = speechsdk.SpeechConfig(subscription=AZURE_SPEECH_KEY, region=AZURE_SPEECH_REGION)
        recog_config.speech_recognition_language = "en-US"

        audio_config = speechsdk.audio.AudioConfig(filename=tmp_out_path)
        recognizer = speechsdk.SpeechRecognizer(speech_config=recog_config, audio_config=audio_config)

        result = recognizer.recognize_once_async().get()

        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            return {"text": (result.text or "").strip()}

        if result.reason == speechsdk.ResultReason.NoMatch:
            return {"text": ""}

        if result.reason == speechsdk.ResultReason.Canceled:
            details = result.cancellation_details
            raise HTTPException(status_code=500, detail=f"Speech recognition failed: {details.error_details}")

        return {"text": ""}

    finally:
        try:
            os.remove(tmp_in_path)
        except:
            pass
        try:
            os.remove(tmp_out_path)
        except:
            pass

@app.post("/speak")
def speak(req: SpeakRequest):
    audio_b64 = synthesize_wav_base64(req.text)
    return {"audio_base64": audio_b64}

@app.post("/transform-drawing")
def transform_drawing(req: TransformDrawingRequest):
    img_bytes = decode_data_url(req.image_base64)

    img = Image.open(BytesIO(img_bytes)).convert("RGBA")
    max_side = 768
    w, h = img.size
    scale = min(max_side / max(w, h), 1.0)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    buf = BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    input_png = buf.getvalue()

    object_in = f"inputs/{uuid.uuid4().hex}.png"
    upload_bytes(GCS_BUCKET, object_in, input_png, "image/png")

    prompt = (
        "Restyle this child drawing into a high-quality 3D cartoon character. "
        "Keep the same pose, silhouette, colors, and key details from the drawing. "
        "Friendly Pixar-style 3D render, soft studio lighting, clean background, high detail."
    )

    result = genai_client.models.generate_images(
        model="imagen-3.0-generate-002",
        prompt=prompt,
    )

    out_bytes = None
    if getattr(result, "generated_images", None):
        gi0 = result.generated_images[0]
        if getattr(gi0, "image", None) and getattr(gi0.image, "image_bytes", None):
            out_bytes = gi0.image.image_bytes
        elif getattr(gi0, "image_bytes", None):
            out_bytes = gi0.image_bytes

    if not out_bytes:
        raise HTTPException(status_code=500, detail="Imagen returned no image bytes")

    return {"avatar_image_base64": bytes_to_data_url_png(out_bytes)}


@app.post("/talking-video")
def talking_video(req: TalkingVideoRequest):
    img_bytes = decode_data_url(req.image_base64)

    img = Image.open(BytesIO(img_bytes)).convert("RGB")
    max_side = 768
    w, h = img.size
    scale = min(max_side / max(w, h), 1.0)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    buf = BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    object_in = f"video_inputs/{uuid.uuid4().hex}.png"
    gs_in = upload_bytes(GCS_BUCKET, object_in, png_bytes, "image/png")

    out_prefix = f"video_outputs/{uuid.uuid4().hex}"
    out_gcs_uri = f"gs://{GCS_BUCKET}/{out_prefix}"

    operation = genai_client.models.generate_videos(
        model="veo-3.1-generate-001",
        prompt=req.prompt,
        image=GenaiImage(gcs_uri=gs_in, mime_type="image/png"),
        config=GenerateVideosConfig(
            output_gcs_uri=out_gcs_uri,
            aspect_ratio="16:9",
        ),
    )

    while not operation.done:
        time.sleep(10)
        operation = genai_client.operations.get(operation)

    if getattr(operation, "error", None):
        raise HTTPException(status_code=500, detail=str(operation.error))

    resp = operation.response or getattr(operation, "result", None)
    if not resp or not getattr(resp, "generated_videos", None):
        raise HTTPException(status_code=500, detail="Veo finished but returned no video")

    v0 = resp.generated_videos[0]
    video_uri = None
    if getattr(v0, "video", None) and getattr(v0.video, "uri", None):
        video_uri = v0.video.uri
    elif getattr(v0, "gcs_uri", None):
        video_uri = v0.gcs_uri

    if not video_uri:
        raise HTTPException(status_code=500, detail="Veo returned no video uri")

    mp4_bytes = download_gcs_to_bytes(video_uri)
    mp4_b64 = base64.b64encode(mp4_bytes).decode("utf-8")
    return {"video_mp4_base64": mp4_b64}


@app.post("/api/veo")
async def veo_from_upload(file: UploadFile = File(...)):
    os.makedirs("tmp", exist_ok=True)
    temp_path = os.path.join("tmp", f"{uuid.uuid4().hex}.png")

    data = await file.read()
    with open(temp_path, "wb") as f:
        f.write(data)

    mp4_gcs_uri = generate_talking_video_from_image(temp_path)

    return JSONResponse({"status": "ok", "video_gcs": mp4_gcs_uri})

@app.post("/generate-video")
async def generate_video(file: UploadFile = File(...)):
    image_bytes = await file.read()

    ct = file.content_type or "image/png"
    ext = ".png"
    if ct == "image/jpeg":
        ext = ".jpg"
    elif ct == "image/webp":
        ext = ".webp"

    object_in = f"video_inputs/{uuid.uuid4().hex}{ext}"
    gs_in = upload_bytes(GCS_BUCKET, object_in, image_bytes, ct)

    output_uri = OUTPUT_GCS_URI.rstrip("/") + "/" + str(uuid.uuid4()) + "/"

    operation = genai_client.models.generate_videos(
        model="veo-3.1-generate-001",
        prompt="The character stands still, blinks, and moves its mouth as if talking.",
        image=GenaiImage(gcs_uri=gs_in, mime_type=ct),
        config=GenerateVideosConfig(
            aspect_ratio="16:9",
            output_gcs_uri=output_uri,
        ),
    )

    while not operation.done:
        time.sleep(10)
        operation = genai_client.operations.get(operation)

    if getattr(operation, "error", None):
        raise HTTPException(status_code=500, detail=str(operation.error))

    resp = operation.response or getattr(operation, "result", None)
    if not resp or not getattr(resp, "generated_videos", None):
        raise HTTPException(status_code=500, detail="Veo finished but returned no video")

    video_uri = resp.generated_videos[0].video.uri
    return JSONResponse({"status": "ok", "video_uri": video_uri})
