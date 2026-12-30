"""The server of the contract review: the API under `/v1/contracts` and the screen at `/`.

It runs apart from the paper search, so it needs neither a vector database nor an API key. There is
no login. It answers only under the names of this computer, and the screen may load nothing from
another site, so a contract stays on the machine.
"""

import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, unquote

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from meridian.contracts.document import UnreadableError
from meridian.contracts.parties import Parties
from meridian.contracts.review import Choice, ContractSummary, Review
from meridian.contracts.service import ContractService, NotDecidableError, build_service
from meridian.contracts.word_changes import UnwritableError

# ============= Constants =============

UI_DIR = Path(__file__).parent / "ui"
MISSING_UI = "<p>The review screen is not built. Run <code>make contracts-screen</code>.</p>"
MAX_NAME_LENGTH = 200
MAX_NOTE_LENGTH = 2_000
MAX_EDIT_LENGTH = 20_000
# a name of a party goes into the middle of a sentence
PARTY_NAME_PATTERN = r"^[^\x00-\x1f\x7f{}\[\]]*$"
WORD_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
SECURITY_HEADER_DICT = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


# ============= Schemas =============


class ContractList(BaseModel):
    """Every contract, newest first, and what an upload may hold."""

    contracts: list[ContractSummary]
    upload_megabytes: int
    # why no contract can be checked
    problem: str


class DecisionRequest(BaseModel):
    """What a reviewer decided about a clause type, with the new words unless it was rejected."""

    clause: str
    choice: Choice
    note: str = Field(default="", max_length=MAX_NOTE_LENGTH)
    text: str = Field(default="", max_length=MAX_EDIT_LENGTH)


class PartiesRequest(BaseModel):
    """What the contract calls us and the other party; an empty name is guessed."""

    we: str = Field(max_length=100, pattern=PARTY_NAME_PATTERN)
    they: str = Field(max_length=100, pattern=PARTY_NAME_PATTERN)


# ============= Helpers =============


async def read_body(request: Request, max_bytes: int) -> bytes:
    """Return the body, and stop as soon as it is too large."""
    data = bytearray()
    async for block in request.stream():
        data += block
        if len(data) > max_bytes:
            raise HTTPException(413, f"The file is larger than {max_bytes // 2**20} MB.")
    return bytes(data)


def file_name(value: str) -> str:
    """Return the name of an upload without a path and without characters that cannot be shown."""
    name = unquote(value).replace("\\", "/").rsplit("/", 1)[-1]
    shown = "".join(char for char in name if unicodedata.category(char)[0] != "C")
    return shown.strip()[:MAX_NAME_LENGTH] or "Contract"


# ============= App =============


def create_app(service: ContractService | None = None) -> FastAPI:
    """
    Create the application.

    Parameters
    ----------
    service : ContractService or None
        Injected service for tests; built from the settings when None.
    """
    contracts = service or build_service()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        contracts.reader.start()
        yield
        await run_in_threadpool(contracts.reader.stop)

    app = FastAPI(
        title="Meridian contract review", lifespan=lifespan, docs_url=None, redoc_url=None
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=contracts.config.allowed_hosts)

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers.update(SECURITY_HEADER_DICT)
        return response

    # ---------- API ----------

    @app.get("/v1/contracts")
    def list_contracts() -> ContractList:
        return ContractList(
            contracts=contracts.summaries(),
            upload_megabytes=contracts.config.limits.upload_megabytes,
            problem=contracts.reader.problem,
        )

    # the name comes in a header of its own, which a page of another site cannot send
    @app.post("/v1/contracts", status_code=201)
    async def upload_contract(
        request: Request, x_file_name: Annotated[str, Header(max_length=2_000)]
    ) -> ContractSummary:
        data = await read_body(request, contracts.config.limits.upload_megabytes * 2**20)
        try:
            return await run_in_threadpool(contracts.upload, file_name(x_file_name), data)
        except UnreadableError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/v1/contracts/{contract_id}")
    def get_review(contract_id: str) -> Review:
        try:
            return contracts.review(contract_id)
        except KeyError as error:
            raise HTTPException(404, "This contract does not exist.") from error

    @app.post("/v1/contracts/{contract_id}/decisions", status_code=201)
    def decide(contract_id: str, body: DecisionRequest) -> Review:
        try:
            return contracts.decide(
                contract_id, body.clause, body.choice, body.note.strip(), body.text
            )
        except KeyError as error:
            raise HTTPException(404, "This contract does not exist.") from error
        except NotDecidableError as error:
            raise HTTPException(409, str(error)) from error

    @app.put("/v1/contracts/{contract_id}/parties")
    def set_parties(contract_id: str, body: PartiesRequest) -> Review:
        try:
            parties = Parties(body.we.strip(), body.they.strip())
            return contracts.set_parties(contract_id, parties)
        except KeyError as error:
            raise HTTPException(404, "This contract does not exist.") from error

    @app.get("/v1/contracts/{contract_id}/word", response_class=Response)
    def get_word_file(contract_id: str) -> Response:
        try:
            name, data = contracts.word_file(contract_id)
        except KeyError as error:
            raise HTTPException(404, "This contract does not exist.") from error
        except UnwritableError as error:
            raise HTTPException(409, str(error)) from error
        attachment = f"attachment; filename*=UTF-8''{quote(name)}"
        return Response(data, media_type=WORD_TYPE, headers={"Content-Disposition": attachment})

    # ---------- screen ----------

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def screen() -> Response:
        page = UI_DIR / "index.html"
        return FileResponse(page) if page.is_file() else HTMLResponse(MISSING_UI, 503)

    # the screen can be built while the server runs
    assets = StaticFiles(directory=UI_DIR / "assets", check_dir=False)
    app.mount("/assets", assets, name="assets")
    return app


def cli_serve(args) -> int:
    """`meridian contracts serve`: run the contract review on this computer."""
    import uvicorn

    print(f"Contract review: http://localhost:{args.port}/")
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_config=None)
    return 0
