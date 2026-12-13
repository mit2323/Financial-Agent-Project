import os
import re
import threading
import tenacity
from dotenv import load_dotenv
from langsmith import traceable

load_dotenv()

_DEFAULT_MODELS = {
    "ollama": "qwen2.5-coder:7b",
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-2.0-flash",
}

# Thread-local, not global: LangGraph runs each node's function call in
# its own worker thread (see graph.py's parallel branches), so a plain
# module-level bool would race across concurrently-running nodes. Read
# by agents/timing.py's timed() decorator, which resets this right before
# calling the node function and reads it right after — both calls happen
# synchronously in the same thread as the node itself, so this correctly
# scopes to "did THIS node's LLM call(s) use the fallback" even though
# the underlying worker thread is reused across many unrelated node calls
# over a run's lifetime.
_local = threading.local()
# Serialize Groq calls within this process so parallel graph branches do not
# repeatedly exhaust the same account's small per-minute token allowance.
_groq_lock = threading.Lock()


def _retry_delay(exc):
    """Honor a provider's retry-after header, with its message as a fallback."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {}) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        match = re.search(r"try again in\s+(?:(\d+(?:\.\d+)?)m)?(\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
        if match:
            return float(match.group(1) or 0) * 60 + float(match.group(2))
        return None


def _is_retryable(exc):
    status = getattr(exc, "status_code", None)
    if status == 429:
        delay = _retry_delay(exc)
        # Do not hold the app open for a daily quota reset.
        return delay is None or delay <= 120
    return status in (408, 409, 500, 502, 503, 504) or isinstance(exc, (TimeoutError, ConnectionError))


def _wait_for_retry(retry_state):
    exc = retry_state.outcome.exception()
    delay = _retry_delay(exc) if getattr(exc, "status_code", None) == 429 else None
    if delay is not None:
        return delay + 1
    return tenacity.wait_exponential_jitter(initial=2, max=20)(retry_state)


def reset_fallback_flag() -> None:
    _local.used_fallback = False


def fallback_was_used() -> bool:
    return getattr(_local, "used_fallback", False)


def _log_before_retry(retry_state: tenacity.RetryCallState) -> None:
    """
    Announces a retry in the console instead of letting it silently eat
    time. LangChain's built-in `.with_retry()` doesn't expose a
    before-sleep hook (checked its source — `RunnableRetry` only takes a
    fixed stop/wait/retry-type set, nothing pluggable), which is why this
    project uses tenacity directly instead.
    """
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    wait = retry_state.next_action.sleep if retry_state.next_action else None
    wait_str = f"{wait:.1f}s" if wait is not None else "unknown"
    print(
        f"[Retry] attempt {retry_state.attempt_number} failed "
        f"({type(exc).__name__}: {exc}); waiting {wait_str} before retrying..."
    )


@traceable(
    name="LLM provider attempt",
    run_type="chain",
    process_inputs=lambda inputs: {
        key: inputs[key] for key in ("provider_name", "phase", "attempt_number")
    },
    # The nested LangChain model call records its own response; avoid a
    # duplicate copy on this diagnostic span.
    process_outputs=lambda result: {"completed": True} if result is not None else {},
)
def _invoke_provider_attempt(provider_name, phase, attempt_number, invoke, args, kwargs):
    return invoke(*args, **kwargs)


class _RetryingRunnable:
    """
    Thin wrapper adding logged retry-with-backoff around any LangChain
    Runnable's .invoke(). Exists because .with_retry() has no hook to log
    an in-progress retry — without this, a 30s+ delay (like the
    bull_rebuttal outlier) looks like unexplained slowness instead of a
    visible, diagnosable retry.
    """

    def __init__(self, runnable, *, serialize=False, attempts=5,
                 provider_name="unknown", phase="primary"):
        self._runnable = runnable
        self._serialize = serialize
        self._provider_name = provider_name
        self._phase = phase
        self._retrying = tenacity.Retrying(
            stop=tenacity.stop_after_attempt(attempts),
            retry=tenacity.retry_if_exception(_is_retryable),
            wait=_wait_for_retry,
            before_sleep=_log_before_retry,
            reraise=True,
        )

    def invoke(self, *args, **kwargs):
        if self._serialize:
            with _groq_lock:
                return self._invoke_with_retries(args, kwargs)
        return self._invoke_with_retries(args, kwargs)

    def _invoke_with_retries(self, args, kwargs):
        for attempt in self._retrying:
            with attempt:
                return _invoke_provider_attempt(
                    self._provider_name, self._phase,
                    attempt.retry_state.attempt_number,
                    self._runnable.invoke, args, kwargs,
                )


class _FailoverRunnable:
    """
    Wraps a primary provider's (already-retrying) runnable with an
    automatic fallback to a secondary runnable — local Ollama — for the
    case a `_RetryingRunnable` can't fix on its own: a hard cap like
    Groq's daily token limit (TPD), where every one of the 5 backoff
    attempts hits the same "not resetting for hours" error. Falls back
    exactly once per .invoke() call (no chained/repeated failover); if
    the fallback also fails, that exception is what surfaces.
    """

    def __init__(self, primary, fallback, primary_name: str, fallback_name: str):
        self._primary = primary
        self._fallback = fallback
        self._primary_name = primary_name
        self._fallback_name = fallback_name

    def invoke(self, *args, **kwargs):
        try:
            return self._primary.invoke(*args, **kwargs)
        except Exception as e:
            print(
                f"[Failover] {self._primary_name} failed "
                f"({type(e).__name__}: {e}); falling back to {self._fallback_name} "
                f"for this call..."
            )
            try:
                result = self._fallback.invoke(*args, **kwargs)
            except Exception as fallback_error:
                raise RuntimeError(
                    f"Primary model {self._primary_name} failed ({type(e).__name__}: {e}). "
                    f"Fallback {self._fallback_name} also failed ({type(fallback_error).__name__}: {fallback_error}). "
                    "Check the primary model and quota; for Ollama, start the server and pull the configured model."
                ) from fallback_error
            _local.used_fallback = True
            return result


def _build_raw_llm(provider: str, model: str, temperature: float):
    """Constructs the raw (un-retried, un-failed-over) chat model for one provider."""
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=temperature)

    if provider == "groq":
        # pyrefly: ignore [missing-import]
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, temperature=temperature, api_key=os.getenv("GROQ_API_KEY"), max_retries=0)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        # .env stores this as GEMINI_API_KEY (matches the name Google's own
        # docs/AI Studio use) — GOOGLE_API_KEY was never actually set, which
        # would have silently sent google_api_key=None to the client.
        return ChatGoogleGenerativeAI(
            model=model, temperature=temperature, google_api_key=os.getenv("GEMINI_API_KEY")
        )

    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Supported: ollama, groq, gemini.")


def get_llm(role: str = None, temperature: float = 0.2, structured_output=None):
    """
    Builds a LangChain chat model purely from .env configuration, so
    swapping providers (Ollama / Groq / Gemini / ...) never requires
    touching agent code — only .env changes.

    Resolution order, given an optional `role` (e.g. "risk_agent"):
      1. `{ROLE}_LLM_PROVIDER` / `{ROLE}_MODEL` — per-agent override
      2. `LLM_PROVIDER` / `{PROVIDER}_MODEL`     — global default
      3. Built-in fallback model per provider

    Default provider is now Groq (was Ollama) — Groq's hosted 70B model
    consistently outperformed local Ollama on this project's ratio/stance
    reasoning (see .env's per-role comments), so it's the intended
    default everywhere; Ollama is kept as the automatic safety net below
    rather than something you opt into per-role.

    Example: set REPORT_WRITER_LLM_PROVIDER=gemini in .env to route just
    the Report Writer to Gemini for stronger prose instead.

    `structured_output`: optional Pydantic model class. If given,
    `.with_structured_output()` is applied to BOTH the primary and
    fallback raw models before either is wrapped — the retry/failover
    wrappers only expose `.invoke()`, not `with_structured_output`, so
    this has to happen first.

    Transient failures are retried up to five times. Groq calls are
    serialized within this process and 429 retry-after delays are honored.
    When the primary fails, Ollama is attempted once; both errors are
    reported if it is unavailable too.
    """
    prefix = f"{role.upper()}_" if role else ""

    provider = os.getenv(f"{prefix}LLM_PROVIDER", os.getenv("LLM_PROVIDER", "groq")).lower()
    default_model = _DEFAULT_MODELS.get(provider, "")
    model = os.getenv(f"{prefix}MODEL", os.getenv(f"{provider.upper()}_MODEL", default_model))

    llm = _build_raw_llm(provider, model, temperature)
    if structured_output is not None:
        llm = llm.with_structured_output(structured_output)

    # Wraps every call in automatic, LOGGED retry-with-backoff. This
    # matters more now that several agents run in parallel (see
    # graph.py) — concurrent calls to the same provider can trip a
    # per-minute token/request rate limit (e.g. Groq free tier: 8000
    # TPM) even though sequential calls wouldn't have. Without this, a
    # single transient 429 crashes the entire pipeline run instead of
    # just pausing and retrying.
    primary = _RetryingRunnable(
        llm, serialize=provider == "groq", provider_name=f"{provider}:{model}",
    )

    if provider == "ollama":
        # Already the fallback provider itself — nothing to fail over to.
        return primary

    fallback_model = os.getenv("OLLAMA_MODEL", _DEFAULT_MODELS["ollama"])
    fallback_llm = _build_raw_llm("ollama", fallback_model, temperature)
    if structured_output is not None:
        fallback_llm = fallback_llm.with_structured_output(structured_output)
    fallback = _RetryingRunnable(
        fallback_llm, attempts=1, provider_name=f"ollama:{fallback_model}", phase="fallback",
    )

    return _FailoverRunnable(
        primary, fallback,
        primary_name=f"{provider}:{model}", fallback_name=f"ollama:{fallback_model}",
    )
