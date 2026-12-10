"""HTTP resource limits for the single-user Studio server."""
from starlette.exceptions import HTTPException

MAX_REQUEST_BYTES = 24 * 1024 * 1024


class _BodyTooLarge(HTTPException):
    def __init__(self):
        super().__init__(413, "request body exceeds 24 MiB")


class RequestSizeLimit:
    """Bound streamed request bodies before framework parsing, even without Content-Length."""

    def __init__(self, app, max_bytes=MAX_REQUEST_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        from starlette.responses import JSONResponse

        total = 0
        started = False

        async def bounded_receive():
            nonlocal total
            message = await receive()
            if message['type'] == 'http.request':
                total += len(message.get('body', b''))
                if total > self.max_bytes:
                    raise _BodyTooLarge()
            return message

        async def tracked_send(message):
            nonlocal started
            if message['type'] == 'http.response.start':
                started = True
            await send(message)

        headers = dict(scope.get('headers', []))
        try:
            if int(headers.get(b'content-length', b'0')) > self.max_bytes:
                raise _BodyTooLarge()
        except _BodyTooLarge:
            return await JSONResponse({'detail': 'request body exceeds 24 MiB'}, 413)(scope, receive, send)
        except ValueError:
            return await JSONResponse({'detail': 'invalid Content-Length'}, 400)(scope, receive, send)
        try:
            await self.app(scope, bounded_receive, tracked_send)
        except _BodyTooLarge:
            if started:
                raise
            await JSONResponse({'detail': 'request body exceeds 24 MiB'}, 413)(scope, receive, send)
