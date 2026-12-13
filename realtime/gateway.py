"""Small CPU web tier. No raw model files are exposed, even to a caller."""

import asyncio
import hmac
import logging
import secrets

from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect

from .catalog import AVATARS, DEFAULT, PREVIEWS, VOICES


async def allocate(worker, avatar, voice):
    import modal

    # Only the URL crosses this queue. The browser streams directly to the GPU.
    async with modal.Queue.ephemeral.aio() as addresses:
        ticket = secrets.token_urlsafe(32)
        call = await worker.call.spawn.aio(addresses, ticket, avatar, voice)
        address = asyncio.create_task(addresses.get.aio(timeout=210))
        complete = asyncio.create_task(call.get.aio())
        try:
            done, _ = await asyncio.wait([address, complete], return_when=asyncio.FIRST_COMPLETED)
            if complete in done:
                complete.result()
                raise RuntimeError("The session ended before connecting")
            url = address.result()
            if not url or not url.startswith("wss://"):
                raise RuntimeError("Missing media URL")
            return {"url": url, "ticket": ticket}
        except BaseException:
            await call.cancel.aio()
            raise
        finally:
            address.cancel()
            complete.cancel()
            await asyncio.gather(address, complete, return_exceptions=True)


def website(key, worker, static="/web", previews=PREVIEWS):
    def authorized(candidate):
        return bool(
            key
            and isinstance(candidate, str)
            and hmac.compare_digest(candidate.encode(), key.encode())
        )

    async def assets(req):
        if not authorized(req.headers.get("authorization", "").removeprefix("Bearer ")):
            return Response(status_code=401)
        name = req.path_params.get("name")
        if name is None:
            return JSONResponse({"avatars": AVATARS, "voices": VOICES, "default": DEFAULT})
        if name.removesuffix("-small") not in AVATARS:
            return Response(status_code=404)
        path = previews / (name + ".jpg")
        if not path.is_file():
            return Response(status_code=503)
        return FileResponse(path, headers={"Cache-Control": "private, no-store"})

    async def warm(req):
        # Load the models while the caller is still on the page, before Start call.
        if not authorized(req.headers.get("authorization", "").removeprefix("Bearer ")):
            return Response(status_code=401)
        await worker.warm.spawn.aio()
        return Response(status_code=202)

    async def connect(ws):
        await ws.accept()
        try:
            req = await asyncio.wait_for(ws.receive_json(), 8)
            if not isinstance(req, dict) or not authorized(req.get("key")):
                return await ws.close(4003)
            avatar, voice = req.get("avatar"), req.get("voice")
            if not isinstance(avatar, str) or avatar not in AVATARS or voice not in VOICES:
                return await ws.close(4004)
            pending = asyncio.create_task(allocate(worker, avatar, voice))
            closing = asyncio.create_task(ws.receive())
            try:
                done, _ = await asyncio.wait(
                    (pending, closing), return_when=asyncio.FIRST_COMPLETED
                )
                if pending in done:
                    await ws.send_json(pending.result())
                    await ws.close()
            finally:
                closing.cancel()
                pending.cancel()
                await asyncio.gather(closing, pending, return_exceptions=True)
        except (WebSocketDisconnect, TimeoutError, ValueError):
            return
        except Exception:
            logging.getLogger(__name__).exception("Could not start GPU worker")
            await ws.close(4011)

    return Starlette(
        routes=[
            Route("/api/catalog", assets),
            Route("/api/preview/{name}", assets),
            Route("/api/warm", warm, methods=["POST"]),
            WebSocketRoute("/session", connect),
            Mount("/", app=StaticFiles(directory=static, html=True)),
        ]
    )
