from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .model import LocalModel


@dataclass
class Agent:
    name: str
    role: str
    model: LocalModel
    tools: List[Callable] = field(default_factory=list)
    instructions: List[str] = field(default_factory=list)
    markdown: bool = False
    show_tool_calls: bool = False
    team: List[Any] = field(default_factory=list)

    def call_tools(self, **kwargs) -> Dict[str, Any]:
        results = {}
        for tool in self.tools:
            try:
                tool_name = getattr(tool, "__name__", tool.__class__.__name__)
                if self.show_tool_calls:
                    print(f"[tool] Calling {tool_name} with {kwargs}")
                results[tool_name] = tool(**kwargs)
            except Exception as e:
                results[tool_name] = {"error": str(e)}
        return results

    def generate(self, prompt: str, **generate_kwargs) -> str:
        prompt_with_instr = "\n".join(self.instructions + [prompt])
        try:
            text = self.model.generate(prompt_with_instr, **generate_kwargs)
            return text
        except Exception as e:
            return f"[AgentGenerateError] {e}"

    def run(self, prompt: str, **kwargs) -> dict:
        """Run the agent: call tools, ask team agents, then generate final text.
        Returns a dictionary with (tools, team_responses, result).
        """
        # Extract generation-related kwargs and use them for generation, pass others to tools
        gen_keys = set(["max_new_tokens", "max_length", "truncation"]) 
        generate_kwargs = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in gen_keys}
        tools_out = self.call_tools(**kwargs) if self.tools else {}
        team_out = {}
        for teammate in self.team:
            try:
                # Prefer teammates' run() method so they can call tools and generate richer responses
                if hasattr(teammate, "run"):
                    team_out[teammate.name] = teammate.run(prompt)
                else:
                    team_out[teammate.name] = teammate.generate(prompt)
            except Exception as e:
                team_out[teammate.name] = {"error": str(e)}

        # Append tool and team outputs into the prompt for the model
        context_parts = [prompt]
        if tools_out:
            context_parts.append("TOOLS:\n" + str(tools_out))
        if team_out:
            context_parts.append("TEAM_RESPONSES:\n" + str(team_out))
        try:
            result = self.generate("\n\n".join(context_parts), **generate_kwargs)
        except Exception as e:
            result = f"[AgentRunError] {e}"
        return {"tools": tools_out, "team": team_out, "result": result}
