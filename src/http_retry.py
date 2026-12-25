"""HTTP POST retry with exponential backoff.

Provides ``_request_with_retry`` — a thin wrapper around
``urllib.request.urlopen`` that retries on transient failures
(5xx, 429, URLError, TimeoutError) with exponential backoff + jitter.

No external dependencies.  Designed for the three sync HTTP POST call
sites in the job-search codebase (daemon health check, Telegram
sendMessage, Telegram editMessageText).
"""

import random
import time
import urllib.error
import urllib.request


def _request_with_retry(
    req: urllib.request.Request,
    timeout: int,
    *,
    attempts: int = 3,
    base_backoff_s: float = 1.0,
    logger=None,
) -> bytes:
    """POST *req* with retry, returning the response body.

    Parameters
    ----------
    req:
        Fully-prepared ``urllib.request.Request`` (method, headers, data).
    timeout:
        Socket-level timeout passed to ``urlopen``.
    attempts:
        Maximum number of tries (default 3).
    base_backoff_s:
        Base delay in seconds for exponential backoff.  Actual delay is
        ``base_backoff_s * 2 ** (attempt - 1) + random.uniform(0, 0.5)``.
    logger:
        Optional logger.  When set, emits ``logger.warning`` on each
        retry and ``logger.error`` on final failure.

    Returns
    -------
    bytes
        The response body on success.

    Raises
    ------
    urllib.error.HTTPError
        On final failure — any HTTP error except 429 is raised immediately
        (no retry) since 4xx are client errors; 429 and 5xx are retried.
    urllib.error.URLError
        On final failure after all retries are exhausted.
    TimeoutError
        On final timeout after all retries are exhausted.
    """
    if attempts < 1:
        raise ValueError(f"attempts must be >= 1, got {attempts}")
    last_exc: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_exc = e
            # Do NOT retry 4xx (client errors) except 429 (rate-limit).
            if 400 <= e.code < 500 and e.code != 429:
                if logger:
                    logger.error(
                        "HTTP request failed with %d (not retried): %s",
                        e.code,
                        e,
                    )
                raise
        except (urllib.error.URLError, TimeoutError) as e:
            last_exc = e
        # Any other exception type is not retried.
        except Exception:
            raise

        if attempt < attempts:
            delay = base_backoff_s * 2 ** (attempt - 1) + random.uniform(0, 0.5)
            if logger:
                logger.warning(
                    "HTTP retry %d/%d: %s", attempt, attempts, last_exc
                )
            time.sleep(delay)

    # All attempts exhausted — log and raise.
    if logger:
        logger.error(
            "HTTP request failed after %d attempts: %s", attempts, last_exc
        )
    raise last_exc  # type: ignore[misc]  # guaranteed set by loop
