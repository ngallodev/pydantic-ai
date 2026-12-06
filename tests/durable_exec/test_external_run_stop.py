from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

import pytest

from pydantic_ai import Agent, ModelMessage, RunCancelled, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentNode, CapabilityOrdering, NodeResult
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_graph import End
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.conftest import try_import

with try_import() as dbos_imports_successful:
    from dbos import DBOS, DBOSConfig, SetWorkflowID, WorkflowHandleAsync

    from pydantic_ai.durable_exec.dbos import DBOSDurability

with try_import() as prefect_imports_successful:
    from prefect import flow, task
    from prefect.cache_policies import INPUTS, RUN_ID, TASK_SOURCE
    from prefect.context import AsyncClientContext, FlowRunContext, TaskRunContext
    from prefect.input import acreate_flow_run_input, adelete_flow_run_input, afilter_flow_run_input

    from pydantic_ai.durable_exec.prefect import PrefectDurability

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return 'asyncio'


class SimulatedProcessCrash(BaseException):
    pass


def assert_completed_effect(exc: RunCancelled, run_id: str) -> str:
    assert exc.run_id == run_id
    assert exc.usage.requests == 1
    parts = [part for message in exc.all_messages() for part in message.parts]
    calls = [part for part in parts if isinstance(part, ToolCallPart)]
    returns = [part for part in parts if isinstance(part, ToolReturnPart)]
    assert [(part.tool_name, part.tool_call_id) for part in calls] == [('effect', 'one')]
    assert [(part.tool_name, part.tool_call_id, part.content, part.outcome) for part in returns] == [
        ('effect', 'one', 'recorded work', 'success')
    ]
    return json.dumps(
        json.loads(
            exc.all_messages_json(),
            object_hook=lambda item: {key: value for key, value in item.items() if key != 'timestamp'},
        ),
        sort_keys=True,
    )


def assert_task_uncancelled() -> None:
    task = asyncio.current_task()
    assert task is not None and task.cancelling() == 0


@pytest.mark.skipif(not dbos_imports_successful(), reason='dbos not installed')
@pytest.mark.xdist_group(name='dbos')
async def test_dbos_external_stop_replays_completed_work(tmp_path: Path) -> None:
    config: DBOSConfig = {
        'name': 'pydantic_external_stop_test',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
        'enable_otlp': False,
        'application_version': 'external-stop-test-v1',
    }
    dbos = DBOS(config=config)
    DBOS.launch()
    started = asyncio.Event()
    release = asyncio.Event()
    models: list[int] = []
    effects: list[str] = []
    decisions: list[dict[str, str] | None] = []
    histories: list[str] = []
    continuations: list[str] = []
    workflow_id = 'pydantic-external-stop-replay'
    run_id = 'agent-run-a'
    stop = {'run_id': run_id, 'action': 'stop'}

    class StopControl(AbstractCapability[object]):
        async def before_model_request(
            self, ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            assert DBOS.step_id is None
            assert ctx.run_id == run_id
            decision = await DBOS.recv_async(f'stop-{ctx.run_id}', timeout_seconds=0)
            decisions.append(decision)
            if decision == stop:
                ctx.cancel()
                await asyncio.sleep(0)
                raise asyncio.CancelledError
            return request_context

    def request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        models.append(len(messages))
        assert len(models) == 1, f'the next model request ran after stop observation: {decisions!r}'
        return ModelResponse(parts=[ToolCallPart('effect', {}, tool_call_id='one')])

    @DBOS.step(name='external_stop.effect')
    async def record_effect() -> str:
        effects.append('ran')
        started.set()
        await asyncio.wait_for(release.wait(), READINESS_WAIT_TIMEOUT)
        return 'recorded work'

    async def effect() -> str:
        return await record_effect()

    agent = Agent(
        FunctionModel(request),
        name='external_stop_dbos',
        tools=[effect],
        capabilities=[StopControl(), DBOSDurability()],
    )

    @DBOS.step(name='external_stop.continue')
    async def continue_after_stop() -> str:
        continuations.append('continued')
        return 'continued'

    @DBOS.workflow(name='external_stop_replay')
    async def run_workflow() -> str:
        try:
            await agent.run('go', run_id=run_id)
        except RunCancelled as exc:
            assert_task_uncancelled()
            histories.append(assert_completed_effect(exc, run_id))
        else:
            raise AssertionError('agent completed despite external stop')
        # Reading the inbox again proves retrying the send left no second delivery.
        assert await DBOS.recv_async(f'stop-{run_id}', timeout_seconds=0) is None
        result = await continue_after_stop()
        if len(histories) == 1:
            raise SimulatedProcessCrash
        return result

    try:
        with SetWorkflowID(workflow_id):
            running = asyncio.create_task(run_workflow())
        try:
            await asyncio.wait_for(started.wait(), READINESS_WAIT_TIMEOUT)
            assert decisions == [None]
            idempotency_key = f'external-stop-{run_id}'
            await dbos.send_async(workflow_id, stop, topic=f'stop-{run_id}', idempotency_key=idempotency_key)
            await dbos.send_async(workflow_id, stop, topic=f'stop-{run_id}', idempotency_key=idempotency_key)
            release.set()
            with pytest.raises(SimulatedProcessCrash):
                await asyncio.wait_for(running, READINESS_WAIT_TIMEOUT)
        finally:
            release.set()
            if not running.done():
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)

        completed_steps = await DBOS.list_workflow_steps_async(workflow_id)
        DBOS.destroy()
        restarted = DBOS(config=config)
        assert restarted is not dbos
        DBOS.launch()
        handle: WorkflowHandleAsync[str] = await DBOS.retrieve_workflow_async(workflow_id)
        assert await asyncio.wait_for(handle.get_result(), READINESS_WAIT_TIMEOUT) == 'continued'
        assert decisions == [None, stop, None, stop]
        assert len(histories) == 2 and histories[0] == histories[1]
        assert models == [1] and effects == ['ran'] and continuations == ['continued']
        assert await DBOS.list_workflow_steps_async(workflow_id) == completed_steps
    finally:
        DBOS.destroy()


@pytest.mark.skipif(not prefect_imports_successful(), reason='prefect not installed')
@pytest.mark.xdist_group(name='prefect')
async def test_prefect_external_stop_is_run_scoped_and_cached_on_retry(prefect_test_server: Iterator[None]) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    tools: list[str] = []
    model_calls: list[int] = []
    observations: list[tuple[str, int, bool]] = []
    decisions: list[tuple[str, bool]] = []
    histories: list[str] = []
    attempts: list[UUID] = []
    flow_id: UUID | None = None
    cancelled_run_id = 'agent-run-a'
    unaffected_run_id = 'agent-run-b'

    async def lookup(target: UUID, key: str) -> bool:
        async with AsyncClientContext.get_or_create():
            records = await afilter_flow_run_input(key_prefix=key, limit=10, flow_run_id=target)
        return any(record.key == key and record.decoded_value == {'action': 'stop'} for record in records)

    @task(persist_result=True, cache_policy=INPUTS + RUN_ID + TASK_SOURCE)
    async def read_stop(target: UUID, run_id: str, boundary: int) -> bool:
        assert TaskRunContext.get() is not None
        found = await lookup(target, f'stop-{run_id}')
        observations.append((run_id, boundary, found))
        return found

    class StopControl(AbstractCapability[object]):
        id = 'external_stop_control'

        def get_ordering(self) -> CapabilityOrdering:
            return CapabilityOrdering(wraps=(PrefectDurability,))

        async def before_model_request(
            self, ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            nonlocal flow_id
            assert TaskRunContext.get() is None
            assert flow_id is not None
            assert ctx.run_id is not None
            found = await read_stop(flow_id, ctx.run_id, ctx.run_step)
            decisions.append((ctx.run_id, found))
            if found:
                ctx.cancel()
                await asyncio.sleep(0)
                raise asyncio.CancelledError
            return request_context

    def request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        model_calls.append(len(messages))
        if len(model_calls) == 1:
            return ModelResponse(parts=[ToolCallPart('effect', {}, tool_call_id='one')])
        if len(model_calls) == 2:
            return ModelResponse(parts=[TextPart('other run completed')])
        raise AssertionError('a cached model request ran again during flow retry')

    async def effect() -> str:
        tools.append('ran')
        started.set()
        await asyncio.wait_for(release.wait(), READINESS_WAIT_TIMEOUT)
        return 'recorded work'

    agent = Agent(
        FunctionModel(request),
        name='external_stop_prefect',
        tools=[effect],
        capabilities=[StopControl(), PrefectDurability()],
    )

    @task
    async def continue_after_stop() -> str:
        return 'continued'

    @flow(name='external-stop-run-scoped-retry', retries=1)
    async def run_flow() -> str:
        nonlocal flow_id
        context = FlowRunContext.get()
        assert context is not None and context.flow_run is not None
        assert flow_id is None or flow_id == context.flow_run.id
        flow_id = context.flow_run.id
        attempts.append(flow_id)
        with pytest.raises(RunCancelled) as exc:
            await agent.run('go', run_id=cancelled_run_id)
        assert_task_uncancelled()
        histories.append(assert_completed_effect(exc.value, cancelled_run_id))
        other_run = await agent.run('other run', run_id=unaffected_run_id)
        assert other_run.output == 'other run completed'
        assert await continue_after_stop() == 'continued'
        if len(attempts) == 1:
            assert flow_id is not None and await lookup(flow_id, f'stop-{cancelled_run_id}')
            async with AsyncClientContext.get_or_create():
                await adelete_flow_run_input(key=f'stop-{cancelled_run_id}', flow_run_id=flow_id)
            raise RuntimeError('retry with the source stop record unavailable')
        assert flow_id is not None and not await lookup(flow_id, f'stop-{cancelled_run_id}')
        return 'continued'

    running = asyncio.create_task(run_flow())
    try:
        await asyncio.wait_for(started.wait(), READINESS_WAIT_TIMEOUT)
        assert flow_id is not None
        assert observations == [(cancelled_run_id, 1, False)]
        async with AsyncClientContext.get_or_create():
            await acreate_flow_run_input(key=f'stop-{cancelled_run_id}', value={'action': 'stop'}, flow_run_id=flow_id)
        release.set()
        assert await asyncio.wait_for(running, READINESS_WAIT_TIMEOUT) == 'continued'
    finally:
        release.set()
        if not running.done():
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)

    assert len(attempts) == 2 and len(histories) == 2 and histories[0] == histories[1]
    assert model_calls == [1, 1] and tools == ['ran']
    assert observations == [(cancelled_run_id, 1, False), (cancelled_run_id, 2, True), (unaffected_run_id, 1, False)]
    assert decisions == [
        (cancelled_run_id, False),
        (cancelled_run_id, True),
        (unaffected_run_id, False),
        (cancelled_run_id, False),
        (cancelled_run_id, True),
        (unaffected_run_id, False),
    ]


@pytest.mark.skipif(not prefect_imports_successful(), reason='prefect not installed')
@pytest.mark.xdist_group(name='prefect')
@pytest.mark.parametrize('boundary', ['before_tool_batch', 'after_final_response'])
async def test_prefect_stop_observes_completed_model_before_dispatch_or_success(
    prefect_test_server: Iterator[None], boundary: str
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    flow_id: UUID | None = None
    tool_calls: list[str] = []
    part = ToolCallPart('effect', {}, tool_call_id='one') if boundary == 'before_tool_batch' else TextPart('finished')

    async def lookup(target: UUID, key: str) -> bool:
        async with AsyncClientContext.get_or_create():
            records = await afilter_flow_run_input(key_prefix=key, flow_run_id=target)
        return any(record.key == key for record in records)

    @task(persist_result=True, cache_policy=INPUTS + RUN_ID + TASK_SOURCE)
    async def read_stop(target: UUID, run_id: str) -> bool:
        return await lookup(target, f'stop-{run_id}')

    class StopControl(AbstractCapability[object]):
        id = 'external_stop_control'

        def get_ordering(self) -> CapabilityOrdering:
            return CapabilityOrdering(wraps=(PrefectDurability,))

        async def observe(self, ctx: RunContext[object]) -> None:
            assert flow_id is not None and ctx.run_id is not None
            if await read_stop(flow_id, ctx.run_id):
                ctx.cancel()
                await asyncio.sleep(0)
                raise asyncio.CancelledError

        async def before_node_run(self, ctx: RunContext[object], *, node: AgentNode[object]) -> AgentNode[object]:
            if boundary == 'before_tool_batch' and Agent.is_call_tools_node(node):
                await self.observe(ctx)
            return node

        async def after_node_run(
            self,
            ctx: RunContext[object],
            *,
            node: AgentNode[object],
            result: NodeResult[object],
        ) -> NodeResult[object]:
            if boundary == 'after_final_response' and isinstance(result, End):
                await self.observe(ctx)
            return result

    async def request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        started.set()
        await asyncio.wait_for(release.wait(), READINESS_WAIT_TIMEOUT)
        return ModelResponse(parts=[part])

    async def effect() -> str:
        tool_calls.append('dispatched')
        return 'effect'

    agent = Agent(
        FunctionModel(request),
        name=f'external_stop_{boundary}',
        tools=[effect],
        capabilities=[StopControl(), PrefectDurability()],
    )

    @flow(name=f'external-stop-{boundary}')
    async def run_flow() -> str:
        nonlocal flow_id
        context = FlowRunContext.get()
        assert context is not None and context.flow_run is not None
        flow_id = context.flow_run.id
        with pytest.raises(RunCancelled) as exc:
            await agent.run('go', run_id='agent-run')
        responses = [message for message in exc.value.all_messages() if isinstance(message, ModelResponse)]
        assert len(responses) == 1 and responses[0].parts == [part]
        assert_task_uncancelled()
        return 'continued'

    running = asyncio.create_task(run_flow())
    try:
        await asyncio.wait_for(started.wait(), READINESS_WAIT_TIMEOUT)
        assert flow_id is not None
        async with AsyncClientContext.get_or_create():
            await acreate_flow_run_input(key='stop-agent-run', value={'action': 'stop'}, flow_run_id=flow_id)
        release.set()
        assert await asyncio.wait_for(running, READINESS_WAIT_TIMEOUT) == 'continued'
    finally:
        release.set()
        if not running.done():
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)

    assert not tool_calls
