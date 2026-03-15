
import os
from datetime import datetime

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def join_title_body(row, title_col="title", body_col="body"):
    title = str(row.get(title_col, "")).strip()
    body = str(row.get(body_col, "")).strip()
    if title and body:
        return f"{title} {body}"
    return title or body
