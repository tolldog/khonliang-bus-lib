"""khonliang-bus-lib: agent library for the khonliang-bus platform.

Everything an agent author needs to register with the bus, handle
requests, publish events, manage session context, and test handlers.

Quick start::

    from khonliang_bus import BaseAgent, Skill, handler

    class MyAgent(BaseAgent):
        agent_type = "my_agent"
        module_name = "my_agent.agent"
        version = "0.1.0"

        def register_skills(self):
            return [Skill("do_thing", "Does a thing", {"x": {"type": "string"}})]

        @handler("do_thing")
        async def do_thing(self, args):
            return {"result": args.get("x", "")}

    if __name__ == "__main__":
        import asyncio
        agent = MyAgent.from_cli()
        asyncio.run(agent.start())

For testing::

    from khonliang_bus.testing import AgentTestHarness

    harness = AgentTestHarness(MyAgent)
    result = await harness.call("do_thing", {"x": "hello"})
"""

__version__ = "0.6.0"

from khonliang_bus.agent import (
    BaseAgent,
    Collaboration,
    Skill,
    Welcome,
    WelcomeEntryPoint,
    handler,
)
from khonliang_bus.client import BusClient, Message
from khonliang_bus.context import (
    RequestContext,
    bus_request_fields,
    bus_request_headers,
    current_origin,
    current_request,
    origin_is_trusted,
)
from khonliang_bus.docindex import (
    ByteSpan,
    HeadingPath,
    HeadingSegment,
    MarkdownSection,
    QuoteAnchor,
    QuoteAnchorWire,
    QuoteMatch,
    TreeChild,
    encode_tree_v1,
    extract_markdown_sections,
    make_quote_anchor,
    match_quote_anchor,
    normalize_text,
    section_hash,
    tree_hash,
    verify_quote_anchor,
)
from khonliang_bus.store_client import (
    ArtifactHoldSpec,
    ArtifactImportRow,
    DocumentArtifact,
    DocumentHandle,
    DocumentOutline,
    DocumentSpec,
    IndexedGrep,
    IndexedSearchHit,
    OutlineEntry,
    SectionText,
    StoreAmbiguous,
    StoreBudget,
    StoreCapacity,
    StoreClient,
    StoreConflict,
    StoreError,
    StoreHeld,
    StoreInvalid,
    StoreNotFound,
    StoreStaleAnchor,
    StoreUnavailable,
    VerifiedQuote,
)
from khonliang_bus.versioning import add_version_flag, resolve_version
from khonliang_bus.registry import (
    AggregationMethod,
    CapabilityRoute,
    ContextNeed,
    CostLevel,
    ExecutionMode,
    ExecutionProfile,
    ExecutionRun,
    LatencyClass,
    Locality,
    ModelSize,
    OutputContract,
    OutputMode,
    ProviderDescriptor,
    ProviderStatus,
    ProviderType,
    ReasoningLevel,
    RegistryValue,
    RunTier,
    RuntimeProfile,
    SkillAuthority,
    SkillDescriptor,
    SkillStatus,
)

__all__ = [
    "AggregationMethod",
    "BaseAgent",
    "BusClient",
    "CapabilityRoute",
    "Collaboration",
    "ContextNeed",
    "CostLevel",
    "ExecutionMode",
    "ExecutionProfile",
    "ExecutionRun",
    "LatencyClass",
    "Locality",
    "Message",
    "ModelSize",
    "OutputContract",
    "OutputMode",
    "ProviderDescriptor",
    "ProviderStatus",
    "ProviderType",
    "ReasoningLevel",
    "RegistryValue",
    "RequestContext",
    "RunTier",
    "RuntimeProfile",
    "Skill",
    "SkillAuthority",
    "SkillDescriptor",
    "SkillStatus",
    "Welcome",
    "WelcomeEntryPoint",
    "add_version_flag",
    "bus_request_fields",
    "bus_request_headers",
    "current_origin",
    "current_request",
    "handler",
    "origin_is_trusted",
    "resolve_version",
    "ArtifactHoldSpec",
    "ArtifactImportRow",
    "ByteSpan",
    "DocumentArtifact",
    "DocumentHandle",
    "DocumentOutline",
    "DocumentSpec",
    "HeadingPath",
    "HeadingSegment",
    "IndexedGrep",
    "IndexedSearchHit",
    "MarkdownSection",
    "OutlineEntry",
    "QuoteAnchor",
    "QuoteAnchorWire",
    "QuoteMatch",
    "SectionText",
    "StoreAmbiguous",
    "StoreBudget",
    "StoreCapacity",
    "StoreClient",
    "StoreConflict",
    "StoreError",
    "StoreHeld",
    "StoreInvalid",
    "StoreNotFound",
    "StoreStaleAnchor",
    "StoreUnavailable",
    "TreeChild",
    "VerifiedQuote",
    "encode_tree_v1",
    "extract_markdown_sections",
    "make_quote_anchor",
    "match_quote_anchor",
    "normalize_text",
    "section_hash",
    "tree_hash",
    "verify_quote_anchor",
]
