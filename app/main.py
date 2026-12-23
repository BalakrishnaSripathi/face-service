import logging
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from . import engine

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("face-engine")

app = FastAPI(title="MCP Face Engine", version="1.0.0")


@app.on_event("startup")
def warmup() -> None:
    try:
        engine.get_app()
        logger.info("Face model loaded")
    except Exception as error:
        logger.warning("Face model warmup failed: %s", error)

API_KEY = os.getenv("FACE_SERVICE_API_KEY", "dev-internal-key")
MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.45"))
LIVENESS_THRESHOLD = float(os.getenv("FACE_LIVENESS_THRESHOLD", "0.60"))


def authorize(x_api_key: str = Header(default="")) -> None:
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


class ImageIn(BaseModel):
    imageBase64: str


class VerifyIn(BaseModel):
    imageBase64: str
    embedding: list[float]
    threshold: float | None = None


class Candidate(BaseModel):
    studentId: str
    embedding: list[float]


class IdentifyIn(BaseModel):
    imageBase64: str
    candidates: list[Candidate]
    threshold: float | None = None


class LivenessIn(BaseModel):
    imageBase64: str
    threshold: float | None = None


@app.get("/health")
def health():
    return {"status": "ok", "model": os.getenv("FACE_MODEL_NAME", "buffalo_l")}


@app.post("/v1/detect", dependencies=[Depends(authorize)])
def detect(payload: ImageIn):
    try:
        return engine.detect(payload.imageBase64)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Face engine error: {error}")


@app.post("/v1/embed", dependencies=[Depends(authorize)])
def embed(payload: ImageIn):
    try:
        return engine.embed(payload.imageBase64)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Face engine error: {error}")


@app.post("/v1/verify", dependencies=[Depends(authorize)])
def verify(payload: VerifyIn):
    try:
        return engine.verify(payload.imageBase64, payload.embedding,
                             payload.threshold if payload.threshold is not None else MATCH_THRESHOLD)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Face engine error: {error}")


@app.post("/v1/identify", dependencies=[Depends(authorize)])
def identify(payload: IdentifyIn):
    try:
        return engine.identify(payload.imageBase64,
                               [candidate.model_dump() for candidate in payload.candidates],
                               payload.threshold if payload.threshold is not None else MATCH_THRESHOLD)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Face engine error: {error}")


@app.post("/v1/liveness", dependencies=[Depends(authorize)])
def liveness(payload: LivenessIn):
    try:
        return engine.liveness(payload.imageBase64,
                               payload.threshold if payload.threshold is not None else LIVENESS_THRESHOLD)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Face engine error: {error}")
