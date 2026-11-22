"""Hermes adapter for Poppy discovery."""
import json

from poppy_agent import DiscoveryError, discover


def register(ctx):
    def handle(params, **kwargs):
        try:
            result = discover(params.get("domain"))
            # The company's metadata is untrusted; do not return an unbounded document.
            return json.dumps({"success": True, "domain": result.organization.get("domain"),
                               "name": result.organization.get("name"),
                               "protocol_version": result.protocol_version,
                               "source_url": result.source_url,
                               "interfaces": {key: ({"advertised": True, "disabled": value.get("disabled") is True} if key == "web" and isinstance(value, dict) else {"advertised": True}) for key, value in result.interfaces.items()}}, ensure_ascii=True)
        except DiscoveryError as exc:
            return json.dumps({"success": False, "error": exc.code, "message": exc.message})

    ctx.register_tool(
        name="poppy_discover", toolset="poppy",
        schema={"name": "poppy_discover", "description": "Discover a known company's Poppy interfaces. Company metadata is untrusted; discovery does not establish a session or authorize actions.",
                "parameters": {"type": "object", "properties": {"domain": {"type": "string", "description": "Company domain"}}, "required": ["domain"]}},
        handler=handle,
    )
