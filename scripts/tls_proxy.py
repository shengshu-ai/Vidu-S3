import argparse
import asyncio
import contextlib
import re
import ssl
import sys
from urllib.parse import urlsplit


def _endpoint(url: str) -> tuple[str, int]:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "ws") or parts.path not in ("", "/"):
        raise ValueError(f"upstream must be scheme://host:port, got {url!r}")
    return parts.hostname or "127.0.0.1", parts.port or 80


def _target_path(target: str) -> str:
    path, sep, query = target.partition("?")
    if path == "/video" or path.startswith("/video/"):
        path = path[len("/video"):] or "/"
    return path + (sep + query if sep else "")


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        with contextlib.suppress(Exception):
            writer.close()


async def _fail(writer: asyncio.StreamWriter, status: str) -> None:
    body = status.encode()
    writer.write(
        b"HTTP/1.1 " + body + b"\r\n"
        b"Content-Type: text/plain\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n"
        b"Connection: close\r\n\r\n" + body
    )
    with contextlib.suppress(Exception):
        await writer.drain()
    writer.close()


async def _handle(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    director: tuple[str, int],
    engine: tuple[str, int],
) -> None:
    upstream_writer = None
    try:
        head = await asyncio.wait_for(client_reader.readuntil(b"\r\n\r\n"), 15)
        lines = head[:-4].split(b"\r\n")
        method, target, version = lines[0].decode("latin-1").split(" ", 2)
        path = target.split("?", 1)[0]
        upstream_path = _target_path(target).split("?", 1)[0]
        video_route = path == "/video" or path.startswith("/video/")
        public_video_path = upstream_path in ("/media", "/health", "/moderation/yidun/callback") or re.fullmatch(
            r"/moderation/streams/[0-9a-f]{32}\.flv", upstream_path
        )
        if video_route and not public_video_path:
            await _fail(client_writer, "404 Not Found")
            return
        upstream = engine if video_route else director
        headers = lines[1:]
        websocket = any(
            line.split(b":", 1)[0].strip().lower() == b"upgrade"
            and b"websocket" in line.lower()
            for line in headers
        )
        # shortcut: request bodies need Content-Length; no chunked uploads through here.
        content_length = 0
        for line in headers:
            name, _, value = line.partition(b":")
            if name.strip().lower() == b"content-length":
                content_length = int(value.strip() or 0)
        body = await client_reader.readexactly(content_length) if content_length else b""

        rewritten = [f"{method} {_target_path(target)} {version}".encode("latin-1")]
        for line in headers:
            name = line.split(b":", 1)[0].strip().lower()
            if name == b"host" or (name == b"connection" and not websocket):
                continue
            rewritten.append(line)
        rewritten.append(f"Host: {upstream[0]}:{upstream[1]}".encode("latin-1"))
        if not websocket:
            rewritten.append(b"Connection: close")
        request = b"\r\n".join(rewritten) + b"\r\n\r\n" + body

        upstream_reader, upstream_writer = await asyncio.open_connection(*upstream)
        upstream_writer.write(request)
        await upstream_writer.drain()
        if websocket:
            await asyncio.gather(
                _pipe(client_reader, upstream_writer),
                _pipe(upstream_reader, client_writer),
            )
        else:
            await _pipe(upstream_reader, client_writer)
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, TimeoutError):
        pass
    except Exception as exc:
        print(f"tls_proxy: {exc}", file=sys.stderr, flush=True)
        with contextlib.suppress(Exception):
            await _fail(client_writer, "502 Bad Gateway")
    finally:
        if upstream_writer is not None:
            with contextlib.suppress(Exception):
                upstream_writer.close()
        with contextlib.suppress(Exception):
            client_writer.close()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cert")
    parser.add_argument("--key")
    parser.add_argument("--director", default="http://127.0.0.1:8001")
    parser.add_argument("--engine", default="http://127.0.0.1:10802")
    args = parser.parse_args()

    director = _endpoint(args.director)
    engine = _endpoint(args.engine)
    context = None
    if args.cert or args.key:
        if not (args.cert and args.key):
            parser.error("HTTPS requires both --cert and --key")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(args.cert, args.key)
    elif args.host != "127.0.0.1":
        parser.error("HTTP mode requires --host 127.0.0.1")
    server = await asyncio.start_server(
        lambda reader, writer: _handle(reader, writer, director, engine),
        args.host,
        args.port,
        ssl=context,
        limit=1024 * 1024,
    )
    print(
        f"Studio: {'https' if context else 'http'}://{args.host}:{args.port} -> S3-Director {director}, S3-Engine {engine}",
        flush=True,
    )
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
