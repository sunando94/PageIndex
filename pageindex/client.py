"""
Sync and async clients for the PageIndex cloud API.

Usage (sync)::

    from pageindex.client import PageIndexClient

    client = PageIndexClient(api_key="pk-...")
    doc = client.submit_document("report.pdf")
    result = client.wait_until_completed(doc["doc_id"], timeout=300)

Usage (async)::

    from pageindex.client import AsyncPageIndexClient

    client = AsyncPageIndexClient(api_key="pk-...")
    doc = await client.submit_document("report.pdf")
    result = await client.wait_until_completed(doc["doc_id"], timeout=300)

Webhook support::

    doc = client.submit_document("report.pdf",
                                 webhook_url="https://myapp.com/cb")
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional, Union

import aiohttp
import requests

_DEFAULT_BASE_URL = "https://api.pageindex.ai"
_DEFAULT_TIMEOUT = 300
_DEFAULT_POLL_INTERVAL = 5
_TERMINAL_STATUSES = frozenset({"completed", "failed", "error"})


class DocumentTimeoutError(TimeoutError):
    """Raised when polling for document completion exceeds the timeout."""

    def __init__(self, doc_id: str, timeout: float, last_status: str):
        self.doc_id = doc_id
        self.timeout = timeout
        self.last_status = last_status
        super().__init__(
            f"Document {doc_id!r} did not complete within {timeout}s "
            f"(last status: {last_status!r})"
        )


class DocumentProcessingError(RuntimeError):
    """Raised when document processing ends in a non-success state."""

    def __init__(self, doc_id: str, status: str, detail: Optional[str] = None):
        self.doc_id = doc_id
        self.status = status
        self.detail = detail
        msg = f"Document {doc_id!r} processing ended with status {status!r}"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


# ---------------------------------------------------------------------------
# Sync client
# ---------------------------------------------------------------------------

class PageIndexClient:
    """Synchronous client for the PageIndex cloud API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = _DEFAULT_BASE_URL,
        session: Optional[requests.Session] = None,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._session = session or requests.Session()
        self._session.headers.update({"Authorization": f"Bearer {api_key}"})

    # -- core API methods ---------------------------------------------------

    def submit_document(
        self,
        file_path: str,
        *,
        webhook_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Upload a PDF for processing. Returns ``{"doc_id": "..."}``."""
        with open(file_path, "rb") as fh:
            files = {"file": fh}
            data: Dict[str, str] = {}
            if webhook_url:
                data["webhook_url"] = webhook_url
            resp = self._session.post(
                f"{self.base_url}/doc/", files=files, data=data
            )
        resp.raise_for_status()
        return resp.json()

    def get_document(self, doc_id: str) -> Dict[str, Any]:
        """Return document metadata (status, pageNum, description, …)."""
        resp = self._session.get(f"{self.base_url}/doc/{doc_id}/metadata")
        resp.raise_for_status()
        return resp.json()

    def get_tree(
        self, doc_id: str, *, node_summary: bool = True
    ) -> Dict[str, Any]:
        """Return the generated tree structure for a processed document."""
        params = {"node_summary": str(node_summary).lower()}
        resp = self._session.get(
            f"{self.base_url}/doc/{doc_id}/", params=params
        )
        resp.raise_for_status()
        return resp.json()

    def is_retrieval_ready(self, doc_id: str) -> bool:
        """Check whether a document is ready for retrieval."""
        doc = self.get_document(doc_id)
        return doc.get("status") == "completed"

    def delete_document(self, doc_id: str) -> Dict[str, Any]:
        """Delete a document."""
        resp = self._session.delete(f"{self.base_url}/doc/{doc_id}/")
        resp.raise_for_status()
        return resp.json()

    def list_documents(
        self, *, page: int = 1, page_size: int = 20
    ) -> Dict[str, Any]:
        """List documents with pagination."""
        params = {"page": page, "page_size": page_size}
        resp = self._session.get(f"{self.base_url}/docs", params=params)
        resp.raise_for_status()
        return resp.json()

    def chat_completions(
        self,
        messages: List[Dict[str, str]],
        *,
        doc_id: Optional[str] = None,
        stream: bool = False,
    ):
        """Send a chat completion request.

        When *stream* is ``True`` yields chunks as they arrive.
        Otherwise returns the full response dict.
        """
        payload: Dict[str, Any] = {"messages": messages, "stream": stream}
        if doc_id:
            payload["doc_id"] = doc_id

        resp = self._session.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            stream=stream,
        )
        resp.raise_for_status()

        if stream:
            return self._iter_stream(resp)
        return resp.json()

    # -- high-level helpers -------------------------------------------------

    def wait_until_completed(
        self,
        doc_id: str,
        *,
        timeout: float = _DEFAULT_TIMEOUT,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        on_poll: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Block until the document reaches a terminal status.

        Parameters
        ----------
        doc_id : str
            Document identifier returned by :meth:`submit_document`.
        timeout : float
            Maximum seconds to wait (default 300).
        poll_interval : float
            Seconds between status checks (default 5).
        on_poll : callable, optional
            ``on_poll(doc_info)`` is called after every status check,
            useful for logging or progress bars.

        Returns
        -------
        dict
            The final document metadata once processing completes.

        Raises
        ------
        DocumentTimeoutError
            If *timeout* is exceeded.
        DocumentProcessingError
            If the document ends in ``"failed"`` or ``"error"`` status.
        """
        deadline = time.monotonic() + timeout
        last_status = "unknown"

        while time.monotonic() < deadline:
            doc = self.get_document(doc_id)
            last_status = doc.get("status", "unknown")

            if on_poll is not None:
                on_poll(doc)

            if last_status == "completed":
                return doc
            if last_status in ("failed", "error"):
                raise DocumentProcessingError(
                    doc_id, last_status, doc.get("error")
                )

            remaining = deadline - time.monotonic()
            time.sleep(min(poll_interval, max(remaining, 0)))

        raise DocumentTimeoutError(doc_id, timeout, last_status)

    # -- private helpers ----------------------------------------------------

    @staticmethod
    def _iter_stream(resp: requests.Response):
        for line in resp.iter_lines(decode_unicode=True):
            if line:
                yield line

    def close(self):
        self._session.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# Async client
# ---------------------------------------------------------------------------

class AsyncPageIndexClient:
    """Async-native client for the PageIndex cloud API.

    Compatible with ``asyncio``, FastAPI, and other async frameworks.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = _DEFAULT_BASE_URL,
        session: Optional[aiohttp.ClientSession] = None,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._owns_session = session is None
        self._session = session

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={"Authorization": f"Bearer {self.api_key}"}
            )
            self._owns_session = True
        return self._session

    # -- core API methods ---------------------------------------------------

    async def submit_document(
        self,
        file_path: str,
        *,
        webhook_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Upload a PDF for processing. Returns ``{"doc_id": "..."}``."""
        session = await self._get_session()
        data = aiohttp.FormData()
        file_handle = open(file_path, "rb")  # noqa: ASYNC230
        try:
            data.add_field(
                "file", file_handle, filename=file_path.split("/")[-1]
            )
            if webhook_url:
                data.add_field("webhook_url", webhook_url)
            async with session.post(
                f"{self.base_url}/doc/", data=data
            ) as resp:
                resp.raise_for_status()
                return await resp.json()
        finally:
            file_handle.close()

    async def get_document(self, doc_id: str) -> Dict[str, Any]:
        """Return document metadata (status, pageNum, description, …)."""
        session = await self._get_session()
        async with session.get(
            f"{self.base_url}/doc/{doc_id}/metadata"
        ) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def get_tree(
        self, doc_id: str, *, node_summary: bool = True
    ) -> Dict[str, Any]:
        """Return the generated tree structure for a processed document."""
        session = await self._get_session()
        params = {"node_summary": str(node_summary).lower()}
        async with session.get(
            f"{self.base_url}/doc/{doc_id}/", params=params
        ) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def is_retrieval_ready(self, doc_id: str) -> bool:
        """Check whether a document is ready for retrieval."""
        doc = await self.get_document(doc_id)
        return doc.get("status") == "completed"

    async def delete_document(self, doc_id: str) -> Dict[str, Any]:
        """Delete a document."""
        session = await self._get_session()
        async with session.delete(
            f"{self.base_url}/doc/{doc_id}/"
        ) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def list_documents(
        self, *, page: int = 1, page_size: int = 20
    ) -> Dict[str, Any]:
        """List documents with pagination."""
        session = await self._get_session()
        params = {"page": page, "page_size": page_size}
        async with session.get(
            f"{self.base_url}/docs", params=params
        ) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def chat_completions(
        self,
        messages: List[Dict[str, str]],
        *,
        doc_id: Optional[str] = None,
        stream: bool = False,
    ) -> Union[Dict[str, Any], Any]:
        """Send a chat completion request.

        When *stream* is ``True`` returns an async generator yielding chunks.
        Otherwise returns the full response dict.
        """
        session = await self._get_session()
        payload: Dict[str, Any] = {"messages": messages, "stream": stream}
        if doc_id:
            payload["doc_id"] = doc_id

        if stream:
            return self._stream_chat(session, payload)

        async with session.post(
            f"{self.base_url}/chat/completions", json=payload
        ) as resp:
            resp.raise_for_status()
            return await resp.json()

    # -- high-level helpers -------------------------------------------------

    async def wait_until_completed(
        self,
        doc_id: str,
        *,
        timeout: float = _DEFAULT_TIMEOUT,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        on_poll: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Await until the document reaches a terminal status.

        Parameters
        ----------
        doc_id : str
            Document identifier returned by :meth:`submit_document`.
        timeout : float
            Maximum seconds to wait (default 300).
        poll_interval : float
            Seconds between status checks (default 5).
        on_poll : callable, optional
            ``await on_poll(doc_info)`` (or ``on_poll(doc_info)`` if sync)
            is called after every status check.

        Returns
        -------
        dict
            The final document metadata once processing completes.

        Raises
        ------
        DocumentTimeoutError
            If *timeout* is exceeded.
        DocumentProcessingError
            If the document ends in ``"failed"`` or ``"error"`` status.
        """
        deadline = asyncio.get_event_loop().time() + timeout
        last_status = "unknown"

        while asyncio.get_event_loop().time() < deadline:
            doc = await self.get_document(doc_id)
            last_status = doc.get("status", "unknown")

            if on_poll is not None:
                result = on_poll(doc)
                if asyncio.iscoroutine(result):
                    await result

            if last_status == "completed":
                return doc
            if last_status in ("failed", "error"):
                raise DocumentProcessingError(
                    doc_id, last_status, doc.get("error")
                )

            remaining = deadline - asyncio.get_event_loop().time()
            await asyncio.sleep(min(poll_interval, max(remaining, 0)))

        raise DocumentTimeoutError(doc_id, timeout, last_status)

    # -- private helpers ----------------------------------------------------

    async def _stream_chat(self, session, payload):
        async with session.post(
            f"{self.base_url}/chat/completions", json=payload
        ) as resp:
            resp.raise_for_status()
            async for line in resp.content:
                decoded = line.decode("utf-8").strip()
                if decoded:
                    yield decoded

    async def close(self):
        if self._owns_session and self._session and not self._session.closed:
            await self._session.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()
