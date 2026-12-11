import os
import time
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

TRANSIENT_HTTP = (500, 502, 503, 504)


def upload_to_youtube(
    video_path: str,
    title: str,
    description: str,
    tags: list,
    privacy_status: str = "public",
    max_retries: int = 4,
) -> str:
    client_id = os.getenv("YT_CLIENT_ID", "").strip()
    client_secret = os.getenv("YT_CLIENT_SECRET", "").strip()
    refresh_token = os.getenv("YT_REFRESH_TOKEN", "").strip()

    if not (client_id and client_secret and refresh_token):
        raise RuntimeError("Missing YT_CLIENT_ID, YT_CLIENT_SECRET, or YT_REFRESH_TOKEN in GitHub Secrets.")

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    creds.refresh(Request())
    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)

    clean_tags = [t.strip().lstrip("#") for t in tags if t and t.strip()][:25]
    body = {
        "snippet": {
            "title": title[:98],
            "description": description[:4900],
            "tags": clean_tags,
            "categoryId": "1",  # Film & Animation
            "defaultLanguage": "ml",
            "defaultAudioLanguage": "ml",
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(video_path, chunksize=4 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    failures = 0
    while response is None:
        try:
            status, response = request.next_chunk()
            failures = 0
            if status:
                print(f"[YouTube Upload] Progress: {int(status.progress() * 100)}%")
        except HttpError as e:
            if e.resp.status in TRANSIENT_HTTP and failures < max_retries:
                failures += 1
                wait = 2 ** failures
                print(f"[YouTube Upload] HTTP {e.resp.status}, retry {failures} in {wait}s")
                time.sleep(wait)
                continue
            raise
        except (ConnectionError, TimeoutError, OSError) as e:
            if failures < max_retries:
                failures += 1
                wait = 2 ** failures
                print(f"[YouTube Upload] network error ({e}), retry {failures} in {wait}s")
                time.sleep(wait)
                continue
            raise

    video_id = response.get("id")
    if not video_id:
        raise RuntimeError(f"YouTube did not return a video id: {response}")
    return f"https://youtube.com/shorts/{video_id}"
