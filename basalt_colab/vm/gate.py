"""TCP forwarder started only after READY, so port 18080 exists only once every weight byte is in place.

Usage: python3 gate.py LISTEN_PORT TARGET_PORT
"""
import asyncio
import socket
import sys

LISTEN, TARGET = int(sys.argv[1]), int(sys.argv[2])


def nodelay(w: asyncio.StreamWriter) -> None:
    s = w.get_extra_info("socket")
    if s is not None:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


async def pipe(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
    try:
        while True:
            b = await r.read(65536)
            if not b:
                if w.can_write_eof():
                    w.write_eof()
                break
            w.write(b)
            await w.drain()
    except (OSError, asyncio.CancelledError):
        pass


async def handle(cr: asyncio.StreamReader, cw: asyncio.StreamWriter) -> None:
    uw: asyncio.StreamWriter | None = None
    try:
        ur, uw = await asyncio.open_connection("127.0.0.1", TARGET)
        nodelay(cw)
        nodelay(uw)
        await asyncio.gather(pipe(cr, uw), pipe(ur, cw))
    except OSError:
        pass
    finally:
        for w in (cw, uw):
            if w is None:
                continue
            try:
                if not w.is_closing():
                    w.close()
                await w.wait_closed()
            except OSError:
                pass


async def main() -> None:
    srv = await asyncio.start_server(handle, "127.0.0.1", LISTEN, reuse_address=True)
    print(f"gate open {LISTEN} -> {TARGET}", flush=True)
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
