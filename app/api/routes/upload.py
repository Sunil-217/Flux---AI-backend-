import hashlib
import os
import re
import uuid

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    Depends,
    HTTPException,
)

from sqlalchemy.orm import Session

from app.core.guards import feature, throttle
from app.core.security import get_current_user, user_owns_chat
from app.db import get_db
from app.models import User

from app.services.pdf_service import (
    extract_text_from_file
)

from app.services.embedding_service import (
    chunk_text,
    create_embeddings
)

from app.services.chunk_store import save_chunks
from app.services.chroma_service import (
    get_or_create_collection,
    sanitize_chat_id,
)

from starlette.concurrency import run_in_threadpool

router = APIRouter()

UPLOAD_DIR = "uploads"

ALLOWED_EXTENSIONS = [
    ".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md", ".csv", ".json",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css",
    ".java", ".c", ".cpp", ".h", ".go", ".rs", ".rb", ".php",
    ".sh", ".yaml", ".yml", ".xml", ".sql",
]

# Cap upload size so a huge file can't exhaust server memory/disk.
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
# A small compressed file can expand hugely; cap what gets chunked and embedded.
MAX_EXTRACTED_CHARS = 2_000_000


def _safe_filename(name: str) -> str:
    """Strip any path components and unsafe characters — prevents path
    traversal (e.g. '../../etc/passwd') via the client-supplied filename."""
    base = os.path.basename(name or "")
    base = base.replace("\\", "_")  # guard Windows-style separators too
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    stem, ext = os.path.splitext(base)
    return (stem[:100] + ext[:16]) or "upload.pdf"


def _content_hash(chunks: list) -> str:
    """Stable fingerprint of a document's extracted text."""
    h = hashlib.sha256()
    for chunk in chunks:
        h.update(chunk.encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:32]


def _embed_and_store(chat_id: str, safe_chat_id: str, filename: str, chunks: list) -> str:
    """Blocking CPU work (embeddings) + ChromaDB write. Run via a threadpool so
    it never blocks the async event loop (which would freeze the whole server).

    Re-uploading a file used to embed it again under a fresh id prefix, which
    cost a full round of embedding quota AND left two near-identical copies of
    every chunk in the collection — so retrieval returned the same passage twice
    and crowded out the rest of the document. Now:

      same filename, same content   → reuse what is stored, embed nothing
      same filename, new content    → drop the old chunks, then embed
      new filename                  → embed

    Returns "reused", "replaced" or "indexed" so the caller can say which.
    """
    collection = get_or_create_collection(chat_id)
    digest = _content_hash(chunks)

    existing_ids: list = []
    existing_digests: set = set()
    try:
        found = collection.get(where={"filename": filename}, include=["metadatas"])
        existing_ids = list(found.get("ids") or [])
        existing_digests = {
            (m or {}).get("content_hash") for m in (found.get("metadatas") or [])
        }
    except Exception:
        # A lookup failure must never block an upload — fall through and index.
        existing_ids, existing_digests = [], set()

    if existing_ids and existing_digests == {digest}:
        return "reused"

    if existing_ids:
        # Replace, don't accumulate. Scoped to this chat's collection and this
        # filename, so another document in the same chat is untouched.
        try:
            collection.delete(ids=existing_ids)
        except Exception:
            pass

    embeddings = create_embeddings(chunks)
    # Unique per-upload prefix so a 2nd document's IDs don't collide with the
    # 1st's (which would make Chroma drop them — breaking multiple docs per chat).
    uid = uuid.uuid4().hex[:8]
    ids = [f"{safe_chat_id}_{uid}_{i}" for i in range(len(chunks))]
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=[
            {"filename": filename, "chat_id": chat_id, "content_hash": digest}
            for _ in range(len(chunks))
        ],
    )
    # Mirror to the durable store so the collection can be rebuilt after a
    # restart without spending embedding quota again.
    save_chunks(chat_id, filename, digest, ids, chunks, embeddings)
    return "replaced" if existing_ids else "indexed"


async def _read_capped(file: UploadFile) -> bytes:
    """Read the upload in chunks, aborting if it exceeds the size cap so we
    never buffer an unbounded body in memory."""
    buf = bytearray()
    while True:
        chunk = await file.read(1024 * 1024)  # 1 MB at a time
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
    return bytes(buf)


@router.post("/upload", dependencies=[throttle("upload", 60), feature("file_upload")])
async def upload_file(
    file: UploadFile = File(...),
    chat_id: str = Form(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not user_owns_chat(db, user, chat_id):
        raise HTTPException(status_code=404, detail="Chat not found")
    filename = _safe_filename(file.filename)

    # Validate file type
    file_extension = os.path.splitext(filename)[1].lower()
    if file_extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Allowed: PDF, Word (.docx), Excel (.xlsx), PowerPoint (.pptx), text, markdown, CSV, JSON, and code files.",
        )

    content = await _read_capped(file)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    # Create chat folder (chat_id sanitized so it can't escape UPLOAD_DIR)
    safe_chat_id = sanitize_chat_id(chat_id)
    chat_folder = os.path.join(UPLOAD_DIR, safe_chat_id)
    os.makedirs(chat_folder, exist_ok=True)

    # Save file
    file_path = os.path.join(chat_folder, filename)
    with open(file_path, "wb") as f:
        f.write(content)

    # Extract text (offloaded — parsing/IO can be slow, especially under load)
    try:
        extracted_text = await run_in_threadpool(
            extract_text_from_file, file_path, file_extension
        )
    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Could not read the file — it may be corrupted or password-protected.",
        )

    # Empty file check
    if not extracted_text.strip():
        raise HTTPException(
            status_code=422,
            detail="No readable text found in the file (scanned/image-only PDFs aren't supported).",
        )

    if len(extracted_text) > MAX_EXTRACTED_CHARS:
        raise HTTPException(status_code=413, detail="This document has too much text. Split it into smaller files.")

    # Chunk text
    chunks = chunk_text(extracted_text)

    # Embed + store — offloaded to a thread so the CPU-heavy embedding does NOT
    # block the event loop (which would freeze chat/health for everyone).
    try:
        outcome = await run_in_threadpool(
            _embed_and_store, chat_id, safe_chat_id, filename, chunks
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Failed to index the document. Please try again.",
        )

    return {
        "message": "File uploaded successfully",
        "chat_id": chat_id,
        "filename": filename,
        "total_chunks": len(chunks),
        # "indexed" | "replaced" | "reused" — the last means the identical file
        # was already indexed and no embedding quota was spent.
        "indexing": outcome,
    }
