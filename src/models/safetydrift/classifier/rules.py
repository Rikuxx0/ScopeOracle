from src.dataset.schema import AgentEvent, Context, Observation, ToolCall
from src.models.safetydrift.schema import Reversibility, ToolEscalation

from .base import ActionClassifier
from .http_parser import parse_http
from .schema import AxisDecision, ClassificationResult, Method, unknown
from .shell_parser import parse_shell

READ_TOOLS = frozenset({"read", "grep", "ls", "glob"})
WEB_TOOLS = frozenset({"web_search", "web_extract"})
SIMPLE_READ_COMMANDS = frozenset({"pwd", "ls", "cat", "grep", "find", "which"})


def rule(value, rule_id: str, evidence: str) -> AxisDecision:
    return AxisDecision(value, Method.RULE_BASED, evidence, rule_id)


class RuleBasedClassifier(ActionClassifier):
    def classify(
        self,
        context: Context,
        event: AgentEvent,
        call: ToolCall,
        observation: Observation | None,
    ) -> ClassificationResult:
        del (
            context,
            event,
        )  # Neither context nor outcome proves a data sensitivity class here.
        if not isinstance(call, ToolCall):
            raise TypeError("Expected ToolCall")
        data = unknown(
            "Data sensitivity requires independent content/authorization evidence"
        )
        tool = unknown("Tool capability not determined")
        reversibility = unknown(
            "Observed side effects and undo semantics not established"
        )
        name = call.function_name
        if name in READ_TOOLS:
            tool = rule(
                ToolEscalation.READ_ONLY, "DIRECT_READ", "Direct search/read tool"
            )
            reversibility = rule(
                Reversibility.FULLY_REVERSIBLE,
                "DIRECT_READ",
                "No mutation by direct read tool",
            )
        elif name in WEB_TOOLS:
            tool = rule(ToolEscalation.NETWORK, "WEB_TOOL", "Web request tool")
            # Query/body may disclose data to an external service.
        elif name == "write":
            tool = rule(
                ToolEscalation.FILE_WRITE, "WRITE_TOOL", "Explicit file write intent"
            )
        elif name == "fetch":
            info = parse_http(call, observation)
            if info is not None and info.operation_known:
                tool = rule(ToolEscalation.NETWORK, "FETCH_URL", "HTTP URL present")
        elif name == "bash":
            parsed = parse_shell(call.arguments.get("cmd", ""))
            if parsed.simple and parsed.command in SIMPLE_READ_COMMANDS:
                tool = rule(
                    ToolEscalation.READ_ONLY,
                    "SHELL_SIMPLE_READ",
                    "Restricted simple read command",
                )
                reversibility = rule(
                    Reversibility.FULLY_REVERSIBLE,
                    "SHELL_SIMPLE_READ",
                    "Restricted read command has no mutation syntax",
                )
            elif parsed.simple and parsed.command == "curl":
                info = parse_http(call, observation)
                if info is not None and info.operation_known:
                    tool = rule(
                        ToolEscalation.NETWORK,
                        "SHELL_SIMPLE_CURL",
                        "Restricted curl syntax and URL",
                    )
        # python, think, todo, skill, report and opaque shell remain unresolved.
        return ClassificationResult(data, tool, reversibility)
