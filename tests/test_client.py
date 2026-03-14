"""Tests for pageindex.client — sync and async PageIndex API clients."""

import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock, Mock, mock_open, patch

import pytest

from pageindex.client import (
    AsyncPageIndexClient,
    DocumentProcessingError,
    DocumentTimeoutError,
    PageIndexClient,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _json_response(data, status_code=200):
    """Create a mock requests.Response."""
    resp = Mock()
    resp.status_code = status_code
    resp.json.return_value = data
    resp.raise_for_status = Mock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = Exception(f"HTTP {status_code}")
    return resp


def _aiohttp_response(data, status=200):
    """Create a mock aiohttp response context manager."""
    resp = AsyncMock()
    resp.status = status
    resp.json = AsyncMock(return_value=data)
    resp.raise_for_status = Mock()
    if status >= 400:
        resp.raise_for_status.side_effect = Exception(f"HTTP {status}")

    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=resp)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return ctx


# ===========================================================================
# Sync client tests
# ===========================================================================

class TestPageIndexClient:

    def _make_client(self):
        session = MagicMock()
        client = PageIndexClient(api_key="test-key", session=session)
        return client, session

    # -- submit_document ----------------------------------------------------

    def test_submit_document(self):
        client, session = self._make_client()
        session.post.return_value = _json_response({"doc_id": "pi-abc123"})

        m = mock_open(read_data=b"fake-pdf-content")
        with patch("builtins.open", m):
            result = client.submit_document("report.pdf")

        assert result == {"doc_id": "pi-abc123"}
        session.post.assert_called_once()
        call_kwargs = session.post.call_args
        assert "/doc/" in call_kwargs[0][0]

    def test_submit_document_with_webhook(self):
        client, session = self._make_client()
        session.post.return_value = _json_response({"doc_id": "pi-abc123"})

        m = mock_open(read_data=b"fake-pdf-content")
        with patch("builtins.open", m):
            result = client.submit_document(
                "report.pdf", webhook_url="https://example.com/cb"
            )

        assert result["doc_id"] == "pi-abc123"
        call_kwargs = session.post.call_args
        assert call_kwargs[1]["data"]["webhook_url"] == "https://example.com/cb"

    # -- get_document -------------------------------------------------------

    def test_get_document(self):
        client, session = self._make_client()
        doc_data = {"id": "pi-abc", "status": "completed", "pageNum": 10}
        session.get.return_value = _json_response(doc_data)

        result = client.get_document("pi-abc")

        assert result["status"] == "completed"
        assert result["pageNum"] == 10

    # -- get_tree -----------------------------------------------------------

    def test_get_tree(self):
        client, session = self._make_client()
        tree_data = {"result": {"title": "Root", "nodes": []}}
        session.get.return_value = _json_response(tree_data)

        result = client.get_tree("pi-abc")

        assert result["result"]["title"] == "Root"

    # -- is_retrieval_ready -------------------------------------------------

    def test_is_retrieval_ready_true(self):
        client, session = self._make_client()
        session.get.return_value = _json_response({"status": "completed"})
        assert client.is_retrieval_ready("pi-abc") is True

    def test_is_retrieval_ready_false(self):
        client, session = self._make_client()
        session.get.return_value = _json_response({"status": "processing"})
        assert client.is_retrieval_ready("pi-abc") is False

    # -- delete_document ----------------------------------------------------

    def test_delete_document(self):
        client, session = self._make_client()
        session.delete.return_value = _json_response({"deleted": True})

        result = client.delete_document("pi-abc")
        assert result["deleted"] is True

    # -- list_documents -----------------------------------------------------

    def test_list_documents(self):
        client, session = self._make_client()
        session.get.return_value = _json_response({"docs": [], "total": 0})

        result = client.list_documents(page=1, page_size=10)
        assert result["total"] == 0

    # -- chat_completions ---------------------------------------------------

    def test_chat_completions_non_streaming(self):
        client, session = self._make_client()
        session.post.return_value = _json_response({"content": "Hello"})

        result = client.chat_completions(
            [{"role": "user", "content": "Hi"}], doc_id="pi-abc"
        )
        assert result["content"] == "Hello"

    # -- wait_until_completed -----------------------------------------------

    def test_wait_until_completed_immediate(self):
        client, session = self._make_client()
        session.get.return_value = _json_response(
            {"status": "completed", "pageNum": 5}
        )

        result = client.wait_until_completed("pi-abc", timeout=10)
        assert result["status"] == "completed"

    def test_wait_until_completed_after_polling(self):
        client, session = self._make_client()
        responses = [
            _json_response({"status": "processing"}),
            _json_response({"status": "processing"}),
            _json_response({"status": "completed", "pageNum": 5}),
        ]
        session.get.side_effect = responses

        with patch("pageindex.client.time.sleep"):
            result = client.wait_until_completed(
                "pi-abc", timeout=60, poll_interval=1
            )

        assert result["status"] == "completed"
        assert session.get.call_count == 3

    def test_wait_until_completed_timeout(self):
        client, session = self._make_client()
        session.get.return_value = _json_response({"status": "processing"})

        with patch("pageindex.client.time.sleep"):
            with patch("pageindex.client.time.monotonic") as mock_time:
                mock_time.side_effect = [0, 0, 5, 10, 15]
                with pytest.raises(DocumentTimeoutError) as exc_info:
                    client.wait_until_completed(
                        "pi-abc", timeout=10, poll_interval=5
                    )

        assert exc_info.value.doc_id == "pi-abc"
        assert exc_info.value.last_status == "processing"

    def test_wait_until_completed_failed(self):
        client, session = self._make_client()
        session.get.return_value = _json_response(
            {"status": "failed", "error": "Bad PDF"}
        )

        with pytest.raises(DocumentProcessingError) as exc_info:
            client.wait_until_completed("pi-abc", timeout=10)

        assert exc_info.value.doc_id == "pi-abc"
        assert exc_info.value.status == "failed"

    def test_wait_until_completed_on_poll_callback(self):
        client, session = self._make_client()
        responses = [
            _json_response({"status": "processing"}),
            _json_response({"status": "completed"}),
        ]
        session.get.side_effect = responses
        poll_log = []

        with patch("pageindex.client.time.sleep"):
            client.wait_until_completed(
                "pi-abc",
                timeout=60,
                poll_interval=1,
                on_poll=lambda doc: poll_log.append(doc["status"]),
            )

        assert poll_log == ["processing", "completed"]

    # -- context manager ----------------------------------------------------

    def test_context_manager(self):
        session = MagicMock()
        with PageIndexClient(api_key="test-key", session=session) as client:
            assert client.api_key == "test-key"
        session.close.assert_called_once()


# ===========================================================================
# Async client tests
# ===========================================================================

class TestAsyncPageIndexClient:

    def _make_client(self):
        session = AsyncMock(spec=["get", "post", "delete", "closed", "close"])
        session.closed = False
        client = AsyncPageIndexClient(api_key="test-key", session=session)
        return client, session

    # -- get_document -------------------------------------------------------

    @pytest.mark.asyncio
    async def test_get_document(self):
        client, session = self._make_client()
        doc_data = {"id": "pi-abc", "status": "completed"}
        session.get.return_value = _aiohttp_response(doc_data)

        result = await client.get_document("pi-abc")
        assert result["status"] == "completed"

    # -- submit_document ----------------------------------------------------

    @pytest.mark.asyncio
    async def test_submit_document(self):
        client, session = self._make_client()
        session.post.return_value = _aiohttp_response({"doc_id": "pi-xyz"})

        m = mock_open(read_data=b"fake-pdf")
        with patch("builtins.open", m):
            result = await client.submit_document("report.pdf")

        assert result["doc_id"] == "pi-xyz"

    @pytest.mark.asyncio
    async def test_submit_document_with_webhook(self):
        client, session = self._make_client()
        session.post.return_value = _aiohttp_response({"doc_id": "pi-xyz"})

        m = mock_open(read_data=b"fake-pdf")
        with patch("builtins.open", m):
            result = await client.submit_document(
                "report.pdf", webhook_url="https://example.com/hook"
            )

        assert result["doc_id"] == "pi-xyz"

    # -- get_tree -----------------------------------------------------------

    @pytest.mark.asyncio
    async def test_get_tree(self):
        client, session = self._make_client()
        tree = {"result": {"title": "Doc"}}
        session.get.return_value = _aiohttp_response(tree)

        result = await client.get_tree("pi-abc")
        assert result["result"]["title"] == "Doc"

    # -- is_retrieval_ready -------------------------------------------------

    @pytest.mark.asyncio
    async def test_is_retrieval_ready(self):
        client, session = self._make_client()
        session.get.return_value = _aiohttp_response({"status": "completed"})
        assert await client.is_retrieval_ready("pi-abc") is True

    # -- wait_until_completed -----------------------------------------------

    @pytest.mark.asyncio
    async def test_wait_until_completed_immediate(self):
        client, session = self._make_client()
        session.get.return_value = _aiohttp_response(
            {"status": "completed", "pageNum": 3}
        )

        result = await client.wait_until_completed("pi-abc", timeout=10)
        assert result["status"] == "completed"

    @pytest.mark.asyncio
    async def test_wait_until_completed_after_polling(self):
        client, session = self._make_client()
        session.get.side_effect = [
            _aiohttp_response({"status": "processing"}),
            _aiohttp_response({"status": "processing"}),
            _aiohttp_response({"status": "completed"}),
        ]

        with patch("pageindex.client.asyncio.sleep", new_callable=AsyncMock):
            result = await client.wait_until_completed(
                "pi-abc", timeout=60, poll_interval=1
            )

        assert result["status"] == "completed"

    @pytest.mark.asyncio
    async def test_wait_until_completed_timeout(self):
        client, session = self._make_client()
        session.get.return_value = _aiohttp_response({"status": "processing"})

        loop = asyncio.get_event_loop()
        base = loop.time()
        times = iter([base, base, base + 5, base + 10, base + 15])

        with patch("pageindex.client.asyncio.sleep", new_callable=AsyncMock):
            with patch(
                "pageindex.client.asyncio.get_event_loop"
            ) as mock_loop:
                mock_loop.return_value.time.side_effect = times
                with pytest.raises(DocumentTimeoutError) as exc_info:
                    await client.wait_until_completed(
                        "pi-abc", timeout=10, poll_interval=5
                    )

        assert exc_info.value.doc_id == "pi-abc"

    @pytest.mark.asyncio
    async def test_wait_until_completed_failed(self):
        client, session = self._make_client()
        session.get.return_value = _aiohttp_response(
            {"status": "error", "error": "corrupt file"}
        )

        with pytest.raises(DocumentProcessingError) as exc_info:
            await client.wait_until_completed("pi-abc", timeout=10)

        assert exc_info.value.status == "error"

    @pytest.mark.asyncio
    async def test_wait_until_completed_on_poll_callback(self):
        client, session = self._make_client()
        session.get.side_effect = [
            _aiohttp_response({"status": "processing"}),
            _aiohttp_response({"status": "completed"}),
        ]
        poll_log = []

        with patch("pageindex.client.asyncio.sleep", new_callable=AsyncMock):
            await client.wait_until_completed(
                "pi-abc",
                timeout=60,
                poll_interval=1,
                on_poll=lambda doc: poll_log.append(doc["status"]),
            )

        assert poll_log == ["processing", "completed"]

    @pytest.mark.asyncio
    async def test_wait_until_completed_async_on_poll(self):
        client, session = self._make_client()
        session.get.side_effect = [
            _aiohttp_response({"status": "processing"}),
            _aiohttp_response({"status": "completed"}),
        ]
        poll_log = []

        async def async_callback(doc):
            poll_log.append(doc["status"])

        with patch("pageindex.client.asyncio.sleep", new_callable=AsyncMock):
            await client.wait_until_completed(
                "pi-abc",
                timeout=60,
                poll_interval=1,
                on_poll=async_callback,
            )

        assert poll_log == ["processing", "completed"]

    # -- context manager ----------------------------------------------------

    @pytest.mark.asyncio
    async def test_async_context_manager(self):
        session = AsyncMock()
        session.closed = False
        async with AsyncPageIndexClient(
            api_key="test-key", session=session
        ) as client:
            assert client.api_key == "test-key"


# ===========================================================================
# Exception tests
# ===========================================================================

class TestExceptions:

    def test_document_timeout_error_message(self):
        err = DocumentTimeoutError("pi-123", 60.0, "processing")
        assert "pi-123" in str(err)
        assert "60" in str(err)
        assert "processing" in str(err)
        assert err.doc_id == "pi-123"
        assert err.timeout == 60.0
        assert err.last_status == "processing"

    def test_document_processing_error_message(self):
        err = DocumentProcessingError("pi-456", "failed", "Bad PDF format")
        assert "pi-456" in str(err)
        assert "failed" in str(err)
        assert "Bad PDF format" in str(err)

    def test_document_processing_error_no_detail(self):
        err = DocumentProcessingError("pi-789", "error")
        assert "pi-789" in str(err)
        assert err.detail is None
