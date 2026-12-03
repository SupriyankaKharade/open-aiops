"""Comprehensive test suite for Gateway orchestrator (INT-13)."""

import asyncio
from decimal import Decimal
import pytest

from open_aiops.core.config import ProviderConfig
from open_aiops.core.pricing import PricingRegistry
from open_aiops.events import (
    CircuitState,
    EventDispatcher,
    LifecycleEvent,
    assert_well_formed,
)
from open_aiops.gateway import DeadlineExceeded, Gateway, GatewayResult
from open_aiops.governance.circuit_breaker import CircuitBreakerConfig, CircuitBreakerRegistry
from open_aiops.governance.fallbacks import AllProvidersFailed
from open_aiops.governance.retry import RetryPolicy
from open_aiops.governance.router import ModelRouter, NoProviderAvailable, RouteRequest
from open_aiops.providers.base import ProviderRequest, ProviderResponse, Usage
from open_aiops.providers.errors import (
    AuthError,
    BadRequest,
    ProviderTimeout,
    RateLimitError,
)
from tests.helpers.fake_provider import FakeProvider


def make_router_and_providers():
    p1 = ProviderConfig(
        name="cloud-primary",
        model="gpt-4o",
        cost_per_1k_input_tokens=0.002,
        cost_per_1k_output_tokens=0.006,
        expected_latency_ms=250.0,
    )
    p2 = ProviderConfig(
        name="cloud-fallback",
        model="claude-3-5-sonnet",
        cost_per_1k_input_tokens=0.003,
        cost_per_1k_output_tokens=0.008,
        expected_latency_ms=400.0,
    )
    p3 = ProviderConfig(
        name="local-economy",
        model="llama-3-70b-instruct",
        cost_per_1k_input_tokens=0.0005,
        cost_per_1k_output_tokens=0.0008,
        expected_latency_ms=800.0,
    )
    router = ModelRouter([p1, p2, p3])
    return router, [p1, p2, p3]


def test_gateway_normal_request_success():
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    fake_p1 = FakeProvider("cloud-primary", default_text="Hello from GPT-4o")
    gateway = Gateway(
        router,
        providers={"cloud-primary": fake_p1},
        dispatcher=dispatcher,
    )

    req = ProviderRequest(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello!"}],
        max_output_tokens=50,
    )
    route_req = RouteRequest(input_tokens=10, max_output_tokens=50, max_latency_ms=300.0)
    res = asyncio.run(gateway.complete(req, routing_request=route_req))

    assert isinstance(res, GatewayResult)
    assert res.served_by == "cloud-primary"
    assert res.response.text == "Hello from GPT-4o"
    assert res.attempts == 1
    assert res.cost is not None
    assert res.cost_status == "priced"

    # Invariant: well-formed event sequence
    assert_well_formed(emitted)

    types = [e.type for e in emitted]
    assert types == [
        "RequestStarted",
        "RoutingDecided",
        "AttemptStarted",
        "AttemptSucceeded",
        "RequestCompleted",
    ]


def test_gateway_dynamic_routing_cost_and_latency():
    router, configs = make_router_and_providers()
    gateway = Gateway(
        router,
        providers={
            "local-economy": FakeProvider("local-economy", default_text="Economy resp"),
            "cloud-primary": FakeProvider("cloud-primary", default_text="Fast resp"),
        },
    )

    req = ProviderRequest(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Summary"}],
    )

    # 1. Cost-sensitive -> routes to cheapest: local-economy
    route_cheap = RouteRequest(input_tokens=100, max_output_tokens=100, max_cost=0.001)
    res_cheap = asyncio.run(gateway.complete(req, routing_request=route_cheap))
    assert res_cheap.served_by == "local-economy"

    # 2. Strict latency budget (< 300ms) -> routes to cloud-primary
    route_fast = RouteRequest(input_tokens=100, max_output_tokens=100, max_latency_ms=300.0)
    res_fast = asyncio.run(gateway.complete(req, routing_request=route_fast))
    assert res_fast.served_by == "cloud-primary"


def test_gateway_automated_failover_on_429():
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    # cloud-primary fails with HTTP 429
    fake_p1 = FakeProvider(
        "cloud-primary",
        responses=[RateLimitError(retry_after_s=10.0, provider="cloud-primary")],
    )
    fake_p2 = FakeProvider("cloud-fallback", default_text="Fallback success")

    gateway = Gateway(
        router,
        providers={"cloud-primary": fake_p1, "cloud-fallback": fake_p2},
        dispatcher=dispatcher,
        retry_policy=RetryPolicy(max_attempts=1),  # Fail over immediately
    )

    req = ProviderRequest(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Analyze data"}],
    )
    route_req = RouteRequest(input_tokens=100, max_output_tokens=50, max_latency_ms=500.0)
    res = asyncio.run(gateway.complete(req, routing_request=route_req))

    assert res.served_by == "cloud-fallback"
    assert res.attempts == 2
    assert res.response.text == "Fallback success"

    assert_well_formed(emitted)

    types = [e.type for e in emitted]
    assert "FallbackTriggered" in types
    fallback_event = next(e for e in emitted if e.type == "FallbackTriggered")
    assert fallback_event.from_provider == "cloud-primary"
    assert fallback_event.to_provider == "cloud-fallback"


def test_gateway_same_provider_retry_backoff():
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    # Fails on attempt 1, succeeds on attempt 2
    fake_p1 = FakeProvider(
        "cloud-primary",
        responses=[
            RateLimitError(retry_after_s=0.01, provider="cloud-primary"),
            ProviderResponse(
                text="Success on retry",
                model="gpt-4o",
                usage=Usage(input_tokens=20, output_tokens=30),
            ),
        ],
    )

    async def immediate_sleep(delay: float) -> None:
        pass

    gateway = Gateway(
        router,
        providers={"cloud-primary": fake_p1},
        dispatcher=dispatcher,
        retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0.01, max_delay_s=0.05),
        sleep=immediate_sleep,
    )

    req = ProviderRequest(
        model="gpt-4o",
        messages=[{"role": "user", "content": "test"}],
    )
    route_req = RouteRequest(input_tokens=20, max_output_tokens=30, max_latency_ms=300.0)
    res = asyncio.run(gateway.complete(req, routing_request=route_req))

    assert res.served_by == "cloud-primary"
    assert res.attempts == 2
    assert res.response.text == "Success on retry"

    assert_well_formed(emitted)

    types = [e.type for e in emitted]
    assert types.count("AttemptStarted") == 2
    assert types.count("RetryScheduled") == 1
    assert "AttemptSucceeded" in types


def test_gateway_all_providers_failed():
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    fake_p1 = FakeProvider(
        "cloud-primary",
        responses=[RateLimitError(provider="cloud-primary")],
    )
    fake_p2 = FakeProvider(
        "cloud-fallback",
        responses=[RateLimitError(provider="cloud-fallback")],
    )

    gateway = Gateway(
        router,
        providers={"cloud-primary": fake_p1, "cloud-fallback": fake_p2},
        dispatcher=dispatcher,
        retry_policy=RetryPolicy(max_attempts=1),
    )

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Fail"}])
    route_req = RouteRequest(input_tokens=100, max_output_tokens=50, max_latency_ms=500.0)

    with pytest.raises(AllProvidersFailed):
        asyncio.run(gateway.complete(req, routing_request=route_req))

    assert_well_formed(emitted)
    last_event = emitted[-1]
    assert last_event.type == "RequestFailed"
    assert last_event.error_type == "AllProvidersFailed"


def test_gateway_non_failover_error_raises_immediately():
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    fake_p1 = FakeProvider(
        "cloud-primary",
        responses=[AuthError(message="Invalid API Key", provider="cloud-primary")],
    )
    fake_p2 = FakeProvider("cloud-fallback", default_text="Should not be called")

    gateway = Gateway(
        router,
        providers={"cloud-primary": fake_p1, "cloud-fallback": fake_p2},
        dispatcher=dispatcher,
    )

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Auth"}])
    route_req = RouteRequest(input_tokens=100, max_output_tokens=50, max_latency_ms=500.0)

    with pytest.raises(AuthError):
        asyncio.run(gateway.complete(req, routing_request=route_req))

    assert fake_p2.call_count == 0
    assert_well_formed(emitted)
    assert emitted[-1].type == "RequestFailed"
    assert emitted[-1].error_type == "AuthError"


def test_gateway_no_provider_available_rejection():
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    gateway = Gateway(router, dispatcher=dispatcher)

    # Impossible latency SLA: 50ms
    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Impossible"}])
    route_req = RouteRequest(input_tokens=100, max_output_tokens=50, max_latency_ms=50.0)

    with pytest.raises(NoProviderAvailable):
        asyncio.run(gateway.complete(req, routing_request=route_req))

    assert_well_formed(emitted)
    assert emitted[-1].type == "RequestFailed"
    assert emitted[-1].error_type == "NoProviderAvailable"


def test_gateway_circuit_breaker_skips_open_provider():
    router, configs = make_router_and_providers()
    cb_reg = CircuitBreakerRegistry(
        config=CircuitBreakerConfig(failure_threshold=1, cooldown_s=100.0)
    )

    # Trip breaker for cloud-primary
    breaker = cb_reg.get("cloud-primary")
    breaker.record_failure()
    assert breaker.is_excluded_from_routing()

    fake_p1 = FakeProvider("cloud-primary", default_text="Should be skipped")
    fake_p2 = FakeProvider("cloud-fallback", default_text="Served by fallback")

    gateway = Gateway(
        router,
        providers={"cloud-primary": fake_p1, "cloud-fallback": fake_p2},
        circuit_breakers=cb_reg,
    )

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Check CB"}])
    route_req = RouteRequest(input_tokens=100, max_output_tokens=50, max_latency_ms=500.0)

    res = asyncio.run(gateway.complete(req, routing_request=route_req))
    assert res.served_by == "cloud-fallback"
    assert fake_p1.call_count == 0


def test_gateway_deadline_exceeded():
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    # Simulated slow clock that jumps past deadline
    current_time = 100.0

    def clock():
        nonlocal current_time
        current_time += 10.0  # 10s jump
        return current_time

    gateway = Gateway(
        router,
        providers={"cloud-primary": FakeProvider("cloud-primary")},
        dispatcher=dispatcher,
        clock=clock,
        default_timeout_ms=1000.0,  # 1s timeout
    )

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Slow"}])
    route_req = RouteRequest(input_tokens=10, max_output_tokens=10, max_latency_ms=300.0)

    with pytest.raises(DeadlineExceeded):
        asyncio.run(gateway.complete(req, routing_request=route_req))

    assert_well_formed(emitted)
    assert emitted[-1].type == "RequestFailed"
    assert emitted[-1].error_type == "DeadlineExceeded"


def test_gateway_subscriber_error_does_not_break_request():
    router, configs = make_router_and_providers()

    def bad_subscriber(event):
        raise RuntimeError("Subscriber explosion!")

    dispatcher = EventDispatcher([bad_subscriber])

    gateway = Gateway(
        router,
        providers={"cloud-primary": FakeProvider("cloud-primary", default_text="Resilient")},
        dispatcher=dispatcher,
    )

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Resilience"}])
    route_req = RouteRequest(input_tokens=10, max_output_tokens=10, max_latency_ms=300.0)

    res = asyncio.run(gateway.complete(req, routing_request=route_req))
    assert res.response.text == "Resilient"


def test_gateway_tenant_id_propagation_and_dict_request():
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    gateway = Gateway(
        router,
        providers={"cloud-primary": FakeProvider("cloud-primary")},
        dispatcher=dispatcher,
    )

    dict_req = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Tenant request"}],
        "max_output_tokens": 25,
    }
    route_req = RouteRequest(input_tokens=10, max_output_tokens=25, max_latency_ms=300.0)

    res = asyncio.run(gateway.complete(dict_req, routing_request=route_req, tenant_id="tenant-xyz"))
    assert res.served_by == "cloud-primary"

    assert_well_formed(emitted)
    for event in emitted:
        assert getattr(event, "tenant_id", None) == "tenant-xyz"


def test_gateway_cancellation_releases_half_open_probe_and_well_formed():
    """Verify cancelled request emits AttemptCancelled, RequestFailed(cancelled), releases half-open probe, and passes assert_well_formed."""
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    cur_time = 100.0
    cb_reg = CircuitBreakerRegistry(
        config=CircuitBreakerConfig(failure_threshold=1, cooldown_s=10.0),
        clock=lambda: cur_time,
    )
    breaker = cb_reg.get("cloud-primary")
    breaker.record_failure()  # State is now OPEN

    # Advance time past cooldown so next call transitions OPEN -> HALF_OPEN
    cur_time += 15.0

    started_event = asyncio.Event()

    class StallingProvider:
        async def complete(self, request: ProviderRequest) -> ProviderResponse:
            started_event.set()
            await asyncio.sleep(60.0)
            return ProviderResponse(text="done", model="gpt-4o", usage=Usage(input_tokens=10, output_tokens=10))

    gateway = Gateway(
        router,
        providers={"cloud-primary": StallingProvider()},
        dispatcher=dispatcher,
        circuit_breakers=cb_reg,
        clock=lambda: cur_time,
    )

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Cancel me"}])
    route_req = RouteRequest(input_tokens=10, max_output_tokens=10, max_latency_ms=300.0)

    async def run_and_cancel():
        task = asyncio.create_task(gateway.complete(req, routing_request=route_req))
        await started_event.wait()
        assert breaker.state == CircuitState.HALF_OPEN
        assert breaker._half_open_probe_in_flight is True
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_and_cancel())

    # Probe must be released
    assert breaker._half_open_probe_in_flight is False

    # Event sequence must be well formed
    assert_well_formed(emitted)

    types = [e.type for e in emitted]
    assert types == [
        "RequestStarted",
        "RoutingDecided",
        "AttemptStarted",
        "AttemptCancelled",
        "RequestFailed",
    ]
    assert emitted[-1].error_type == "cancelled"

    # Subsequent before_call() should be able to acquire probe since it was released
    assert breaker.before_call() is True


def test_gateway_call_timeout_with_slow_provider_and_short_deadline():
    """Verify provider taking longer than remaining time is timed out, emitting AttemptFailed, RequestFailed, and releasing probe."""
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    cb_reg = CircuitBreakerRegistry(
        config=CircuitBreakerConfig(failure_threshold=1, cooldown_s=10.0)
    )
    breaker = cb_reg.get("cloud-primary")
    breaker.record_failure()
    # Force into half-open probe
    breaker._state = CircuitState.HALF_OPEN

    class SlowProvider:
        async def complete(self, request: ProviderRequest) -> ProviderResponse:
            await asyncio.sleep(1.0)
            return ProviderResponse(text="slow", model="gpt-4o", usage=Usage(input_tokens=10, output_tokens=10))

    gateway = Gateway(
        router,
        providers={"cloud-primary": SlowProvider()},
        dispatcher=dispatcher,
        circuit_breakers=cb_reg,
        default_timeout_ms=50.0,  # 50ms deadline
    )

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Too slow"}])
    route_req = RouteRequest(input_tokens=10, max_output_tokens=10, max_latency_ms=300.0)

    with pytest.raises(DeadlineExceeded):
        asyncio.run(gateway.complete(req, routing_request=route_req))

    # Probe must be released
    assert breaker._half_open_probe_in_flight is False

    assert_well_formed(emitted)
    types = [e.type for e in emitted]
    assert "AttemptFailed" in types
    assert "RequestFailed" in types

    attempt_failed = next(e for e in emitted if e.type == "AttemptFailed")
    assert attempt_failed.error_type == "DeadlineExceeded"
    assert attempt_failed.retryable is False
    assert attempt_failed.failover_eligible is False

    assert emitted[-1].type == "RequestFailed"
    assert emitted[-1].error_type == "DeadlineExceeded"


def test_gateway_probe_released_on_deadline_exceeded_inside_retry_loop():
    """Verify probe is released if deadline expires inside the retry loop after before_call() acquires it."""
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    breaker_time = 100.0
    cb_reg = CircuitBreakerRegistry(
        config=CircuitBreakerConfig(failure_threshold=1, cooldown_s=10.0),
        clock=lambda: breaker_time,
    )
    breaker = cb_reg.get("cloud-primary")
    breaker.record_failure()
    breaker_time += 15.0  # past cooldown; router.decide() allows cloud-primary, before_call() acquires probe

    # Scripted gateway clock:
    # 1) 100.0 -> request_start_time (deadline_s = 101.0 for default_timeout_ms=1000.0)
    # 2) 100.2 -> outer deadline check (< 101.0, passes into before_call())
    # 3) 101.5 -> inner retry-loop deadline check (>= 101.0, fires after probe is held)
    ticks = iter([100.0, 100.2, 101.5])
    probe_held_at_in_loop_check: list[bool] = []
    call_count = 0

    def clock():
        nonlocal call_count
        call_count += 1
        val = next(ticks)
        if call_count == 3:
            probe_held_at_in_loop_check.append(breaker._half_open_probe_in_flight)
        return val

    gateway = Gateway(
        router,
        providers={"cloud-primary": FakeProvider("cloud-primary")},
        dispatcher=dispatcher,
        circuit_breakers=cb_reg,
        clock=clock,
        default_timeout_ms=1000.0,
    )

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Test"}])
    route_req = RouteRequest(input_tokens=10, max_output_tokens=10, max_latency_ms=300.0)

    with pytest.raises(DeadlineExceeded):
        asyncio.run(gateway.complete(req, routing_request=route_req))

    assert probe_held_at_in_loop_check == [True]
    assert breaker._half_open_probe_in_flight is False
    assert "AttemptStarted" not in [e.type for e in emitted]
    assert emitted[-1].type == "RequestFailed"
    assert emitted[-1].error_type == "DeadlineExceeded"
    assert_well_formed(emitted)


def test_gateway_probe_released_on_missing_adapter_break():
    """Verify probe is released if provider has no registered adapter and breaks from retry loop."""
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    cur_time = 100.0
    cb_reg = CircuitBreakerRegistry(
        config=CircuitBreakerConfig(failure_threshold=1, cooldown_s=10.0),
        clock=lambda: cur_time,
    )
    breaker = cb_reg.get("cloud-primary")
    breaker.record_failure()
    cur_time += 15.0  # past cooldown

    gateway = Gateway(
        router,
        providers={},  # No adapter registered!
        dispatcher=dispatcher,
        circuit_breakers=cb_reg,
        clock=lambda: cur_time,
        retry_policy=RetryPolicy(max_attempts=1),
    )

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Test"}])
    route_req = RouteRequest(input_tokens=10, max_output_tokens=10, max_latency_ms=300.0)

    with pytest.raises(AllProvidersFailed):
        asyncio.run(gateway.complete(req, routing_request=route_req))

    assert breaker._half_open_probe_in_flight is False
    assert_well_formed(emitted)


def test_gateway_router_circuit_breaker_registry_sharing():
    """Verify Gateway reads the router's circuit breaker registry so RoutingDecided shows circuit_open."""
    p1 = ProviderConfig(name="cloud-primary", model="gpt-4o", cost_per_1k_input_tokens=0.002, cost_per_1k_output_tokens=0.006, expected_latency_ms=250.0)
    p2 = ProviderConfig(name="cloud-fallback", model="claude-3-5-sonnet", cost_per_1k_input_tokens=0.003, cost_per_1k_output_tokens=0.008, expected_latency_ms=400.0)

    cb_reg = CircuitBreakerRegistry(config=CircuitBreakerConfig(failure_threshold=1, cooldown_s=100.0))
    breaker = cb_reg.get("cloud-primary")
    breaker.record_failure()  # Trips breaker

    router = ModelRouter([p1, p2], circuit_breakers=cb_reg)
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    fake_p2 = FakeProvider("cloud-fallback", default_text="Fallback response")
    gateway = Gateway(router, providers={"cloud-fallback": fake_p2}, dispatcher=dispatcher)

    assert gateway.circuit_breakers is router.circuit_breakers

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Test"}])
    res = asyncio.run(gateway.complete(req))

    assert res.served_by == "cloud-fallback"
    routing_event = next(e for e in emitted if e.type == "RoutingDecided")
    assert routing_event.rejected.get("cloud-primary") == "circuit_open"
    assert "cloud-primary" not in routing_event.ranked
    assert_well_formed(emitted)


def test_gateway_fallback_triggered_only_for_actually_tried_provider():
    """Verify FallbackTriggered is only emitted to a provider that will actually be tried."""
    p1 = ProviderConfig(name="cloud-p1", model="m1", cost_per_1k_input_tokens=0.001, cost_per_1k_output_tokens=0.002, expected_latency_ms=100.0)
    p2 = ProviderConfig(name="cloud-p2", model="m2", cost_per_1k_input_tokens=0.002, cost_per_1k_output_tokens=0.003, expected_latency_ms=200.0)
    p3 = ProviderConfig(name="cloud-p3", model="m3", cost_per_1k_input_tokens=0.003, cost_per_1k_output_tokens=0.004, expected_latency_ms=300.0)

    router = ModelRouter([p1, p2, p3])
    cb_reg = CircuitBreakerRegistry(config=CircuitBreakerConfig(failure_threshold=1, cooldown_s=100.0))

    breaker_p2 = cb_reg.get("cloud-p2")
    breaker_p2.record_failure()

    fake_p1 = FakeProvider("cloud-p1", responses=[RateLimitError(provider="cloud-p1")])
    fake_p3 = FakeProvider("cloud-p3", default_text="Success on p3")

    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    gateway = Gateway(
        router,
        providers={"cloud-p1": fake_p1, "cloud-p3": fake_p3},
        circuit_breakers=cb_reg,
        dispatcher=dispatcher,
        retry_policy=RetryPolicy(max_attempts=1),
    )

    req = ProviderRequest(model="m1", messages=[{"role": "user", "content": "Test"}])
    res = asyncio.run(gateway.complete(req))

    assert res.served_by == "cloud-p3"
    assert_well_formed(emitted)

    fallbacks = [e for e in emitted if e.type == "FallbackTriggered"]
    assert len(fallbacks) == 1
    assert fallbacks[0].from_provider == "cloud-p1"
    assert fallbacks[0].to_provider == "cloud-p3"


def test_gateway_all_candidates_skipped_by_breakers_raises_no_provider_available():
    """Verify NoProviderAvailable is raised (not AllProvidersFailed([])) when breakers trip after decide() and skip all candidates."""
    p1 = ProviderConfig(name="cloud-p1", model="m1", cost_per_1k_input_tokens=0.001, cost_per_1k_output_tokens=0.002, expected_latency_ms=100.0)
    router = ModelRouter([p1])
    cb_reg = CircuitBreakerRegistry(config=CircuitBreakerConfig(failure_threshold=1, cooldown_s=100.0))

    emitted: list[LifecycleEvent] = []

    def trip_after_decide(event: LifecycleEvent) -> None:
        emitted.append(event)
        if event.type == "RoutingDecided":
            # Simulate concurrent request tripping the breaker between decide() and before_call()
            cb_reg.get("cloud-p1").record_failure()

    dispatcher = EventDispatcher([trip_after_decide])
    gateway = Gateway(
        router,
        providers={"cloud-p1": FakeProvider("cloud-p1")},
        circuit_breakers=cb_reg,
        dispatcher=dispatcher,
    )

    req = ProviderRequest(model="m1", messages=[{"role": "user", "content": "Test"}])

    with pytest.raises(NoProviderAvailable) as exc_info:
        asyncio.run(gateway.complete(req))

    assert not isinstance(exc_info.value, AllProvidersFailed)
    routing_event = next(e for e in emitted if e.type == "RoutingDecided")
    assert routing_event.ranked == ("cloud-p1",)
    assert emitted[-1].type == "RequestFailed"
    assert emitted[-1].error_type == "NoProviderAvailable"
    assert_well_formed(emitted)


def test_router_providers_property_read_only():
    """Verify ModelRouter.providers returns a list and mutating it does not affect the router."""
    p1 = ProviderConfig(name="p1", model="m1", cost_per_1k_input_tokens=0.001, cost_per_1k_output_tokens=0.002, expected_latency_ms=100.0)
    router = ModelRouter([p1])
    providers = router.providers
    assert providers == [p1]
    providers.append("dummy")  # type: ignore[arg-type]
    assert router.providers == [p1]


def test_gateway_default_rng_is_random():
    """Verify default rng is random.random for production jitter."""
    import random
    p1 = ProviderConfig(name="p1", model="m1", cost_per_1k_input_tokens=0.001, cost_per_1k_output_tokens=0.002, expected_latency_ms=100.0)
    router = ModelRouter([p1])
    gateway = Gateway(router)
    assert gateway._rng is random.random


def test_gateway_provider_timeout_fails_over_when_budget_remains():
    """Verify builtin TimeoutError from a provider fails over when gateway deadline budget remains."""
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    fake_p1 = FakeProvider(
        "cloud-primary",
        responses=[TimeoutError("socket read timed out")],
    )
    fake_p2 = FakeProvider("cloud-fallback", default_text="Fallback after socket timeout")

    gateway = Gateway(
        router,
        providers={"cloud-primary": fake_p1, "cloud-fallback": fake_p2},
        dispatcher=dispatcher,
        default_timeout_ms=30000.0,
    )

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Timeout test"}])
    route_req = RouteRequest(input_tokens=10, max_output_tokens=10, max_latency_ms=500.0)

    res = asyncio.run(gateway.complete(req, routing_request=route_req))
    assert res.served_by == "cloud-fallback"
    assert res.response.text == "Fallback after socket timeout"
    assert res.attempts == 2

    assert_well_formed(emitted)
    attempt_failed = next(e for e in emitted if e.type == "AttemptFailed")
    assert attempt_failed.error_type == "TimeoutError"
    assert attempt_failed.failover_eligible is True
    assert any(
        e.type == "FallbackTriggered"
        and e.from_provider == "cloud-primary"
        and e.to_provider == "cloud-fallback"
        for e in emitted
    )


def test_gateway_cancel_during_retry_sleep_does_not_clobber_other_probe():
    """Verify cancelling during retry sleep emits RequestFailed(cancelled) and does not release another request's probe."""
    router, configs = make_router_and_providers()
    emitted: list[LifecycleEvent] = []
    dispatcher = EventDispatcher([emitted.append])

    cb_reg = CircuitBreakerRegistry(
        config=CircuitBreakerConfig(failure_threshold=2, cooldown_s=10.0)
    )
    breaker = cb_reg.get("cloud-primary")

    fake_p1 = FakeProvider(
        "cloud-primary",
        responses=[RateLimitError(retry_after_s=0.05, provider="cloud-primary")],
    )

    sleeping_event = asyncio.Event()

    async def slow_sleep(delay: float) -> None:
        # Simulate another request owning a half-open probe while this request sleeps
        breaker._state = CircuitState.HALF_OPEN
        breaker._half_open_probe_in_flight = True
        sleeping_event.set()
        await asyncio.sleep(60.0)

    gateway = Gateway(
        router,
        providers={"cloud-primary": fake_p1},
        dispatcher=dispatcher,
        circuit_breakers=cb_reg,
        retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0.05, max_delay_s=1.0),
        sleep=slow_sleep,
    )

    req = ProviderRequest(model="gpt-4o", messages=[{"role": "user", "content": "Cancel sleep"}])
    route_req = RouteRequest(input_tokens=10, max_output_tokens=10, max_latency_ms=300.0)

    async def run_and_cancel():
        task = asyncio.create_task(gateway.complete(req, routing_request=route_req))
        await sleeping_event.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_and_cancel())

    # The other request's half-open probe must NOT have been cleared
    assert breaker._half_open_probe_in_flight is True

    assert_well_formed(emitted)
    types = [e.type for e in emitted]
    assert types == [
        "RequestStarted",
        "RoutingDecided",
        "AttemptStarted",
        "AttemptFailed",
        "RetryScheduled",
        "RequestFailed",
    ]
    assert emitted[-1].error_type == "cancelled"


def test_gateway_divergent_circuit_breaker_registries_rejected():
    """Verify Gateway rejects a different CircuitBreakerRegistry than the router already holds."""
    p1 = ProviderConfig(name="p1", model="m1", cost_per_1k_input_tokens=0.001, cost_per_1k_output_tokens=0.002, expected_latency_ms=100.0)
    reg_a = CircuitBreakerRegistry()
    reg_b = CircuitBreakerRegistry()
    router = ModelRouter([p1], circuit_breakers=reg_a)

    with pytest.raises(ValueError, match="share a single CircuitBreakerRegistry"):
        Gateway(router, circuit_breakers=reg_b)

