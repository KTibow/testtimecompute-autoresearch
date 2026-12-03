"""InferHub API client with pinned routes, strict reasoning mode, per-key budgets, and hourly spend governance."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

INFERENCE_BASE = "https://api.inferhub.dev"
MGMT_BASE = "https://inferhub.dev/api"
DEFAULT_UA = "curl/8.5.0"


class SpendLimitExceeded(RuntimeError):
    """Raised when the per-key hourly cap, session cap, or account reserve floor is hit."""


class InferHubError(RuntimeError):
    """Non-retryable InferHub API error."""

    def __init__(self, status_code: int, message: str, body: Any = None):
        super().__init__(f"InferHub HTTP {status_code}: {message}")
        self.status_code = status_code
        self.body = body


def load_env_file(path: Path | str = ".env") -> dict[str, str]:
    p = Path(path)
    out: dict[str, str] = {}
    if not p.exists():
        return out
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def get_inferhub_key(env_path: Path | str = ".env") -> str:
    key = os.environ.get("INFERHUB_KEY")
    if not key:
        key = load_env_file(env_path).get("INFERHUB_KEY")
    if not key:
        raise RuntimeError("INFERHUB_KEY not found in environment or .env")
    return key


@dataclass
class ModelPricing:
    model_id: str
    official_in: float  # USD per 1M input tokens
    official_out: float  # USD per 1M output tokens
    min_ask_in: float | None = None
    min_ask_out: float | None = None
    reasoning_levels: list[str] | None = None
    supports_cache: bool = False
    catalog_model_id: str | None = None

    def list_cost_usd(
        self, prompt_tokens: int, cached_tokens: int, completion_tokens: int, cache_discount: float = 0.1
    ) -> float:
        uncached = max(0, prompt_tokens - cached_tokens)
        return (
            uncached * self.official_in
            + cached_tokens * self.official_in * cache_discount
            + completion_tokens * self.official_out
        ) / 1_000_000.0


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost_actual_usd: float = 0.0
    cost_list_usd: float = 0.0
    cost_list_uncached_usd: float = 0.0

    @property
    def uncached_prompt_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens)

    @property
    def weighted_tokens(self) -> float:
        """CAISI / Paradigm 3 weighted token metric: 1.0*out + 0.25*uncached_in + 0.02*cached_in."""
        return (
            float(self.completion_tokens)
            + 0.23 * float(self.uncached_prompt_tokens)
            + 0.02 * float(self.prompt_tokens)
        )

    def add(self, other: "TokenUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.cached_tokens += other.cached_tokens
        self.completion_tokens += other.completion_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.total_tokens += other.total_tokens
        self.cost_actual_usd += other.cost_actual_usd
        self.cost_list_usd += other.cost_list_usd
        self.cost_list_uncached_usd += other.cost_list_uncached_usd

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "uncached_prompt_tokens": self.uncached_prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "weighted_tokens": round(self.weighted_tokens, 2),
            "cost_actual_usd": round(self.cost_actual_usd, 8),
            "cost_list_usd": round(self.cost_list_usd, 8),
            "cost_list_uncached_usd": round(self.cost_list_uncached_usd, 8),
        }


@dataclass
class LLMResponse:
    content: str
    reasoning_content: str | None
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    usage: TokenUsage
    latency_s: float
    model_requested: str
    model_returned: str | None
    raw_message: dict[str, Any] = field(default_factory=dict)


class HourlySpendGovernor:
    """Enforces per-key rolling 1h spend limit against actual InferHub charges + account balance reserve."""

    def __init__(
        self,
        api_key: str,
        key_id: str,
        hourly_limit_usd: float = 0.60,
        session_limit_usd: float = 2.00,
        min_balance_reserve_usd: float = 1.50,
        sync_interval_s: float = 30.0,
    ):
        self.api_key = api_key
        self.key_id = key_id
        self.hourly_limit_usd = hourly_limit_usd
        self.session_limit_usd = session_limit_usd
        self.min_balance_reserve_usd = min_balance_reserve_usd
        self.sync_interval_s = sync_interval_s

        self._lock = threading.Lock()
        self._events: deque[tuple[float, float]] = deque()  # (monotonic_ts, cost_usd)
        self._session_spend: float = 0.0
        self._server_1h_spend: float = 0.0
        self._last_balance_usd: float | None = None
        self._last_sync_ts: float = 0.0
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": DEFAULT_UA,
            "Accept": "application/json",
        }

    def _prune(self, now: float) -> None:
        cutoff = now - 3600.0
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def local_1h_spend(self) -> float:
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            return sum(c for _, c in self._events)

    def record_cost(self, cost_usd: float) -> None:
        if cost_usd <= 0:
            return
        with self._lock:
            now = time.monotonic()
            self._events.append((now, cost_usd))
            self._session_spend += cost_usd
            self._prune(now)

    def sync_from_server(self, force: bool = False) -> dict[str, float | None]:
        now = time.monotonic()
        if not force and (now - self._last_sync_ts) < self.sync_interval_s:
            return self.status()

        since = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with httpx.Client(headers=self._headers, timeout=15.0) as client:
            r_logs = client.get(
                f"{MGMT_BASE}/usage/logs",
                params={"apiKey": self.key_id, "from": since, "pageSize": 1},
            )
            r_logs.raise_for_status()
            logs_data = r_logs.json()
            server_1h = float(logs_data.get("totalCostUsdc", "0") or 0.0)

            r_me = client.get(f"{MGMT_BASE}/me")
            r_me.raise_for_status()
            me_data = r_me.json()
            bal_str = (me_data.get("balances") or {}).get("consumer_balance")
            balance = float(bal_str) if bal_str is not None else None

        with self._lock:
            self._server_1h_spend = server_1h
            self._last_balance_usd = balance
            self._last_sync_ts = time.monotonic()
        return self.status()

    def status(self) -> dict[str, float | None]:
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            local_1h = sum(c for _, c in self._events)
            eff_1h = max(local_1h, self._server_1h_spend)
            return {
                "local_1h_usd": round(local_1h, 6),
                "server_1h_usd": round(self._server_1h_spend, 6),
                "effective_1h_usd": round(eff_1h, 6),
                "hourly_limit_usd": self.hourly_limit_usd,
                "session_spend_usd": round(self._session_spend, 6),
                "session_limit_usd": self.session_limit_usd,
                "account_balance_usd": round(self._last_balance_usd, 6)
                if self._last_balance_usd is not None
                else None,
                "min_balance_reserve_usd": self.min_balance_reserve_usd,
            }

    def check_allowed(self, force_sync: bool = False) -> None:
        st = self.sync_from_server(force=force_sync)
        eff_1h = float(st["effective_1h_usd"] or 0.0)
        sess = float(st["session_spend_usd"] or 0.0)
        bal = st["account_balance_usd"]
        if eff_1h >= self.hourly_limit_usd:
            raise SpendLimitExceeded(
                f"Per-key hourly spend limit reached: ${eff_1h:.4f} >= ${self.hourly_limit_usd:.4f} (key {self.key_id})"
            )
        if sess >= self.session_limit_usd:
            raise SpendLimitExceeded(
                f"Session spend limit reached: ${sess:.4f} >= ${self.session_limit_usd:.4f}"
            )
        if bal is not None and bal < self.min_balance_reserve_usd:
            raise SpendLimitExceeded(
                f"Account balance ${bal:.4f} below safety reserve ${self.min_balance_reserve_usd:.4f} (protecting shared account)"
            )


class InferHubClient:
    """Thread-safe / async-capable InferHub inference & key-budget client."""

    def __init__(
        self,
        api_key: str | None = None,
        hourly_limit_usd: float = 0.60,
        session_limit_usd: float = 2.00,
        min_balance_reserve_usd: float = 1.50,
        sticky_wait_s: int = 20,
        timeout_s: float = 300.0,
    ):
        self.api_key = api_key or get_inferhub_key()
        self.sticky_wait_s = sticky_wait_s
        self.timeout_s = timeout_s
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": DEFAULT_UA,
            "Accept": "application/json",
        }
        self.key_id, self.key_name = self._resolve_own_key()
        self.governor = HourlySpendGovernor(
            api_key=self.api_key,
            key_id=self.key_id,
            hourly_limit_usd=hourly_limit_usd,
            session_limit_usd=session_limit_usd,
            min_balance_reserve_usd=min_balance_reserve_usd,
        )
        self.catalog: dict[str, ModelPricing] = {}
        self._load_catalog()

    def _resolve_own_key(self) -> tuple[str, str]:
        prefix = self.api_key[:12]
        with httpx.Client(headers=self._headers, timeout=15.0) as client:
            r = client.get(f"{MGMT_BASE}/keys")
            r.raise_for_status()
            keys = r.json()
        matches = [k for k in keys if k.get("keyPrefix") == prefix]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly 1 key matching prefix {prefix!r}, found {len(matches)}"
            )
        return matches[0]["id"], matches[0]["name"]

    def _load_catalog(self) -> None:
        with httpx.Client(headers=self._headers, timeout=20.0) as client:
            r_models = client.get(f"{INFERENCE_BASE}/v1/models")
            r_models.raise_for_status()
            models = r_models.json().get("data", [])

            r_budgets = client.get(f"{MGMT_BASE}/budgets", params={"apiKeyId": self.key_id})
            r_budgets.raise_for_status()
            budgets = r_budgets.json()

        cat_id_map = {
            f"{b['prefix']}/{b['upstreamModelId']}": b["upstreamCatalogModelId"]
            for b in budgets
        }
        for m in models:
            mid = m["id"]
            p = m.get("pricing") or {}
            if p.get("official_in") is None or p.get("official_out") is None:
                continue
            self.catalog[mid] = ModelPricing(
                model_id=mid,
                official_in=float(p["official_in"]),
                official_out=float(p["official_out"]),
                min_ask_in=float(p["min_ask_in"]) if p.get("min_ask_in") is not None else None,
                min_ask_out=float(p["min_ask_out"]) if p.get("min_ask_out") is not None else None,
                reasoning_levels=m.get("reasoning_levels"),
                supports_cache=bool(m.get("supports_cache", False)),
                catalog_model_id=cat_id_map.get(mid),
            )

    def configure_key_caps(
        self,
        default_min_discount_pct: str = "80.0",
        model_caps: dict[str, dict[str, Any]] | None = None,
        sticky_wait_seconds: int = 20,
    ) -> dict[str, Any]:
        """Configure budgets strictly scoped to THIS API key (never account-level)."""
        results: dict[str, Any] = {"key_id": self.key_id, "key_name": self.key_name}
        with httpx.Client(headers=self._headers, timeout=20.0) as client:
            # 1. Set per-key default discount floor
            r_def = client.put(
                f"{MGMT_BASE}/budgets/default",
                json={
                    "minDiscountPct": default_min_discount_pct,
                    "queueWaitSeconds": 30,
                    "apiKeyId": self.key_id,
                },
            )
            r_def.raise_for_status()
            results["default_budget"] = r_def.json()

            # 2. Set per-key sticky wait
            r_patch = client.patch(
                f"{MGMT_BASE}/keys/{self.key_id}",
                json={"stickyWaitSeconds": sticky_wait_seconds},
            )
            r_patch.raise_for_status()
            results["key_patch"] = r_patch.json()

            # 3. Set per-model hard price caps for this key only
            per_model_results = {}
            for slug, cap in (model_caps or {}).items():
                info = self.catalog.get(slug)
                if not info or not info.catalog_model_id:
                    raise ValueError(f"Model {slug!r} not found in catalog with catalog_model_id")
                payload = dict(cap)
                payload["apiKeyId"] = self.key_id
                r_m = client.put(f"{MGMT_BASE}/budgets/{info.catalog_model_id}", json=payload)
                r_m.raise_for_status()
                per_model_results[slug] = r_m.json()
            results["model_caps"] = per_model_results
        return results

    def _build_request_headers(self, session_id: str | None, strict_reasoning: bool) -> dict[str, str]:
        hdrs = dict(self._headers)
        hdrs["Content-Type"] = "application/json"
        if session_id:
            hdrs["X-Session-Id"] = session_id
            hdrs["X-InferHub-Sticky-Wait"] = str(self.sticky_wait_s)
        if strict_reasoning:
            hdrs["X-InferHub-Reasoning-Mode"] = "strict"
        return hdrs

    def _parse_response(
        self, model: str, data: dict[str, Any], latency_s: float
    ) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            raise InferHubError(500, f"No choices returned: {json.dumps(data)[:500]}", data)
        choice = choices[0]
        msg = choice.get("message") or {}
        usage_raw = data.get("usage") or {}

        prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
        completion_tokens = int(usage_raw.get("completion_tokens") or 0)
        total_tokens = int(usage_raw.get("total_tokens") or (prompt_tokens + completion_tokens))

        prompt_details = usage_raw.get("prompt_tokens_details") or {}
        cached_tokens = int(
            prompt_details.get("cached_tokens")
            or usage_raw.get("prompt_cache_hit_tokens")
            or 0
        )

        comp_details = usage_raw.get("completion_tokens_details") or {}
        reasoning_tokens = int(comp_details.get("reasoning_tokens") or 0)

        cost_actual = float(usage_raw.get("cost") or 0.0)
        pricing = self.catalog.get(model)
        if pricing:
            cost_list = pricing.list_cost_usd(prompt_tokens, cached_tokens, completion_tokens, 0.1)
            cost_list_uncached = pricing.list_cost_usd(prompt_tokens, 0, completion_tokens, 1.0)
        else:
            cost_list = 0.0
            cost_list_uncached = 0.0

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            cost_actual_usd=cost_actual,
            cost_list_usd=cost_list,
            cost_list_uncached_usd=cost_list_uncached,
        )
        self.governor.record_cost(cost_actual)

        # DeepSeek/OpenAI variants may return reasoning_content or reasoning
        reasoning_content = msg.get("reasoning_content")
        if reasoning_content is None and "reasoning" in msg:
            reasoning_content = msg.get("reasoning")

        return LLMResponse(
            content=msg.get("content") or "",
            reasoning_content=reasoning_content,
            tool_calls=msg.get("tool_calls") or [],
            finish_reason=choice.get("finish_reason"),
            usage=usage,
            latency_s=latency_s,
            model_requested=model,
            model_returned=data.get("model"),
            raw_message=msg,
        )

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str | None = None,
        strict_reasoning: bool = True,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        session_id: str | None = None,
        max_retries: int = 6,
    ) -> LLMResponse:
        """Synchronous chat completion with strict reasoning mode, route pinning, and retry logic."""
        if "/" not in model:
            raise ValueError(
                f"Model {model!r} is an unpinned alias! Always pin explicit <prefix>/<model> routes."
            )
        self.governor.check_allowed()

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        hdrs = self._build_request_headers(session_id, strict_reasoning and reasoning_effort is not None)

        last_err: Exception | None = None
        for attempt in range(max_retries):
            t0 = time.monotonic()
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    r = client.post(f"{INFERENCE_BASE}/v1/chat/completions", headers=hdrs, json=payload)
                dt = time.monotonic() - t0

                if r.status_code == 200:
                    return self._parse_response(model, r.json(), dt)

                body_text = r.text[:1000]
                try:
                    body_json = r.json()
                except Exception:
                    body_json = body_text

                # Retryable transient errors
                if r.status_code in (429, 500, 502, 503, 504):
                    retry_after = r.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(30.0, 2.0 ** attempt)
                    time.sleep(max(1.0, min(wait, 45.0)))
                    last_err = InferHubError(r.status_code, body_text, body_json)
                    continue

                # Non-retryable (400 unsupported_reasoning_effort, 402 insufficient_balance, 422 no_provider_under_bid, etc.)
                raise InferHubError(r.status_code, body_text, body_json)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_err = e
                time.sleep(min(30.0, 2.0 ** attempt))

        raise RuntimeError(f"Failed after {max_retries} retries on {model}: {last_err}")

    async def achat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> LLMResponse:
        """Async wrapper executing chat() in a worker thread (keeps sync spend governor rock-solid)."""
        return await asyncio.to_thread(self.chat, model, messages, **kwargs)


def new_session_id() -> str:
    return str(uuid.uuid4())
