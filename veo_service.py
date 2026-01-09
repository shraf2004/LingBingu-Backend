import os
import time
import uuid

from dotenv import load_dotenv
from google.cloud import storage
from google import genai
from google.genai.types import Image, GenerateVideosConfig

load_dotenv()

PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT")
REGION = os.getenv("GOOGLE_CLOUD_REGION")
OUTPUT_GCS_URI = os.getenv("VEO_OUTPUT_GCS")  

if not PROJECT or not REGION or not OUTPUT_GCS_URI:
    raise RuntimeError("Missing env vars. Need GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_REGION, VEO_OUTPUT_GCS")

client = genai.Client(vertexai=True, project=PROJECT, location=REGION)


def upload_file_to_gcs(local_path: str, gcs_prefix: str) -> str:
    """
    Uploads local file to GCS and returns gs://... URI.
    gcs_prefix example: gs://my-bucket/inputs/
    """
    if not gcs_prefix.startswith("gs://"):
        raise ValueError("gcs_prefix must start with gs://")

   
    no_scheme = gcs_prefix[len("gs://") :]
    bucket_name, *rest = no_scheme.split("/", 1)
    prefix_path = rest[0] if rest else ""
    prefix_path = prefix_path.strip("/")
    if prefix_path:
        prefix_path += "/"

    storage_client = storage.Client(project=PROJECT)
    bucket = storage_client.bucket(bucket_name)

    ext = os.path.splitext(local_path)[1].lower() or ".png"
    blob_name = f"{prefix_path}uploads/{uuid.uuid4().hex}{ext}"

    blob = bucket.blob(blob_name)
    blob.upload_from_filename(local_path)

    return f"gs://{bucket_name}/{blob_name}"


def generate_talking_video_from_image(local_image_path: str) -> str:
    """
    1) Uploads image to GCS
    2) Calls Veo image-to-video
    3) Polls until done
    4) Returns the output mp4 GCS URI
    """
    input_gcs = upload_file_to_gcs(local_image_path, OUTPUT_GCS_URI)

    prompt = (
        "Create a short 5–8 second animation.\n"
        "The character stays mostly still.\n"
        "Mouth moves as if the character is talking.\n"
        "Subtle head movement and blinking.\n"
        "Neutral background.\n"
        "Do not change character design."
    )

    operation = client.models.generate_videos(
        model="veo-3.1-generate-001",
        prompt=prompt,
        image=Image(gcs_uri=input_gcs, mime_type="image/png"),
        config=GenerateVideosConfig(
            aspect_ratio="16:9",
            output_gcs_uri=OUTPUT_GCS_URI,
        ),
    )

    
    while not operation.done:
        time.sleep(10)
        operation = client.operations.get(operation.name)

    
    resp = operation.response

    
    candidates = []
    if hasattr(resp, "generated_videos") and resp.generated_videos:
        for v in resp.generated_videos:
            if getattr(v, "gcs_uri", None):
                candidates.append(v.gcs_uri)

    if candidates:
        return candidates[0]

    
    return OUTPUT_GCS_URI.rstrip("/") + "/sample_0.mp4"
