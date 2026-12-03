"""Pass-through proxy between the organisers' evaluator and vLLM that records every model call exactly.

    python record_proxy.py --listen 127.0.0.1:8001 --upstream http://127.0.0.1:8000 --out DIR [--token-ids]

Why: the saved Kaggle traces hold thoughts, calls and tool replies but not the summary written at a cut, so
the exact text the model saw after a cut cannot be rebuilt from them. Training data must be what the model
saw and what it wrote, so the GCP runs record the requests themselves.

How it is used: the driver gives each task its own base URL, ``http://HOST:PORT/tag/<tag>/v1``. The proxy
strips ``/tag/<tag>`` before forwarding, so vLLM sees the same path and body as without the proxy, and
appends one JSON line per call to ``DIR/<tag>.jsonl`` (flushed and synced, so a crash loses at most the call
in flight).

``--token-ids`` adds ``"return_token_ids": true`` to non-streaming chat requests (vLLM's request field that
returns the prompt and completion token ids; it does not change sampling). The ids are recorded and removed
from the reply before it goes back to the client, so the evaluator receives the same JSON as without the
proxy. If the server does not return them the record says so and the rendered text is used instead.
Streaming requests are passed through unchanged and their chunks recorded.

``--clock BASE RATE`` (round 2, review D3): hold each chat reply until ``BASE + completion_tokens / RATE`` seconds
have passed since the request arrived, so every stream runs on Kaggle's clock (measured on Kaggle, one task at a
time: 1.21 s + tokens / 35.5) however many streams share the faster H100. Each record carries ``clock_target``,
``clock_elapsed`` (the server's own time) and ``clock_slower`` (the server alone took longer than the target).

``--sampling-override defaults`` (Idea 1 of the review): agent requests (those offering tools; never the
summary request) are sent with the model's own default sampling (temperature 1.0, top_p 0.95, top_k 64, from its
generation_config.json) instead of the agent's 0.2. The record keeps the agent's original request and notes the
override in ``sampling_override``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

TAG_RE = re.compile(r'^/tag/([A-Za-z0-9_.\-]+)(/.*)$')
TOKEN_ID_FIELDS = ('prompt_token_ids', 'token_ids')
HOP_HEADERS = {'host', 'content-length', 'transfer-encoding', 'connection', 'keep-alive', 'content-encoding'}


def split_tag(path: str) -> tuple[str, str]:
    """``/tag/run1__rich_3894/v1/chat/completions`` -> (``run1__rich_3894``, ``/v1/chat/completions``)."""
    m = TAG_RE.match(path)
    return (m.group(1), m.group(2)) if m else ('untagged', path)


def strip_token_ids(reply: dict) -> tuple[dict, list | None, list | None]:
    """Remove vLLM's token-id fields from a chat completion; return the clean reply and the ids found."""
    prompt_ids = reply.pop('prompt_token_ids', None)
    completion_ids = None
    for choice in reply.get('choices') or []:
        ids = choice.pop('token_ids', None)
        if completion_ids is None and ids is not None:
            completion_ids = ids
    return reply, prompt_ids, completion_ids


class Recorder:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.seq: dict[str, int] = {}
        self.lock = asyncio.Lock()

    async def write(self, tag: str, record: dict) -> None:
        async with self.lock:
            n = self.seq.get(tag, 0)
            self.seq[tag] = n + 1
            record = {'tag': tag, 'seq': n, **record}
            line = json.dumps(record, ensure_ascii=False)
            path = self.out_dir / f'{tag}.jsonl'
            with open(path, 'a', encoding='utf-8') as fh:
                fh.write(line + '\n')
                fh.flush()
                os.fsync(fh.fileno())


DEFAULT_SAMPLING = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 64}   # the checkpoint's generation_config.json


def completion_tokens(reply: dict | None, ids: list | None) -> int:
    if ids is not None:
        return len(ids)
    usage = (reply or {}).get('usage') or {}
    return int(usage.get('completion_tokens') or 0)


def make_app(upstream: str, out_dir: Path, token_ids: bool = False, timeout_s: float = 1800.0,
             clock: tuple[float, float] | None = None, sampling_override: str | None = None) -> web.Application:
    recorder = Recorder(out_dir)
    upstream = upstream.rstrip('/')

    async def on_startup(app):
        # A new upstream connection per call (2026-11-19): with reuse, aiohttp keeps an idle connection 15 s while
        # vLLM's server closes it after 5 s, and a call sent as the server closed it failed in 3 ms with
        # "ServerDisconnectedError" (1 of 5,256 calls of the 31B probe, through the SSH tunnel), which stopped the
        # collection. The agent-to-proxy hop is unchanged; a connect through the tunnel costs ~10 ms of a ~9 s call.
        app['session'] = ClientSession(timeout=ClientTimeout(total=timeout_s), connector=TCPConnector(force_close=True))

    async def on_cleanup(app):
        await app['session'].close()

    async def handle(request: web.Request) -> web.StreamResponse:
        tag, path = split_tag(request.path)
        url = upstream + path + (('?' + request.query_string) if request.query_string else '')
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
        raw = await request.read()
        is_chat = request.method == 'POST' and path.endswith('/chat/completions')
        body = None
        injected = False
        if is_chat:
            try:
                body = json.loads(raw)
            except ValueError:
                body = None
        send = dict(body) if body is not None else None
        override = None
        if send is not None and sampling_override == 'defaults' and send.get('tools'):
            override = {k: send.get(k) for k in DEFAULT_SAMPLING}
            send.update(DEFAULT_SAMPLING)
        if send is not None and token_ids and not send.get('stream') and 'return_token_ids' not in send:
            send['return_token_ids'] = True
            injected = True
        data = json.dumps(send).encode() if (send is not None and (injected or override is not None)) else raw
        t0 = time.time()
        session: ClientSession = request.app['session']
        try:
            async with session.request(request.method, url, data=data, headers=headers) as up:
                if body is not None and body.get('stream'):
                    resp = web.StreamResponse(status=up.status, headers={
                        k: v for k, v in up.headers.items() if k.lower() not in HOP_HEADERS})
                    await resp.prepare(request)
                    chunks = []
                    async for chunk in up.content.iter_any():
                        chunks.append(chunk.decode('utf-8', errors='replace'))
                        await resp.write(chunk)
                    await resp.write_eof()
                    await recorder.write(tag, {'t_start': t0, 't_end': time.time(), 'status': up.status,
                                               'stream': True, 'request': body, 'stream_text': ''.join(chunks)})
                    return resp
                payload = await up.read()
                status = up.status
                out_headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP_HEADERS}
        except Exception as exc:  # the upstream is down or timed out: tell the client as a gateway error
            if is_chat:
                await recorder.write(tag, {'t_start': t0, 't_end': time.time(), 'status': 502, 'stream': False,
                                           'request': body, 'error': f'{type(exc).__name__}: {exc}'})
            return web.Response(status=502, text=json.dumps({'error': f'proxy upstream error: {exc}'}),
                                content_type='application/json')
        if not is_chat or body is None:
            return web.Response(status=status, body=payload, headers=out_headers)
        record = {'t_start': t0, 't_end': time.time(), 'status': status, 'stream': False, 'request': body,
                  'token_ids_requested': injected}
        if override is not None:
            record['sampling_override'] = {'sent': DEFAULT_SAMPLING, 'agent_asked': override}
        try:
            reply = json.loads(payload)
        except ValueError:
            reply = None
        completion_ids = None
        if isinstance(reply, dict):
            reply, prompt_ids, completion_ids = strip_token_ids(reply)
            record.update(response=reply, prompt_token_ids=prompt_ids, completion_token_ids=completion_ids)
            payload = json.dumps(reply).encode() if injected else payload
        else:
            record['response_text'] = payload.decode('utf-8', errors='replace')
        if clock is not None and status == 200:
            target = clock[0] + completion_tokens(reply if isinstance(reply, dict) else None, completion_ids) / clock[1]
            elapsed = time.time() - t0
            record.update(clock_target=round(target, 3), clock_elapsed=round(elapsed, 3),
                          clock_slower=elapsed > target)
            if elapsed < target:
                await asyncio.sleep(target - elapsed)
            record['t_release'] = time.time()
        await recorder.write(tag, record)
        return web.Response(status=status, body=payload, headers=out_headers)

    app = web.Application(client_max_size=64 * 1024 ** 2)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route('*', '/{tail:.*}', handle)
    return app


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--listen', default='127.0.0.1:8001')
    ap.add_argument('--upstream', default='http://127.0.0.1:8000')
    ap.add_argument('--out', required=True)
    ap.add_argument('--token-ids', action='store_true')
    ap.add_argument('--clock', nargs=2, type=float, metavar=('BASE_S', 'TOKENS_PER_S'))
    ap.add_argument('--sampling-override', choices=('defaults',))
    args = ap.parse_args()
    host, port = args.listen.rsplit(':', 1)
    web.run_app(make_app(args.upstream, Path(args.out), token_ids=args.token_ids,
                         clock=tuple(args.clock) if args.clock else None, sampling_override=args.sampling_override),
                host=host, port=int(port), print=None)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
