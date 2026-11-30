from __future__ import annotations

import base64
import binascii
import json
import re
from pathlib import Path

HOST = Path(__file__).resolve().parents[1]
REPO_ROOT = HOST.parents[1]
CURSOR_DOC = REPO_ROOT / "docs" / "integrations" / "cursor.mdx"

HOSTED_MCP_URL = "https://mcp.mem0.ai/mcp/"


def _deeplink_config() -> dict:
    """Decode the one-click Cursor deeplink config from docs/integrations/cursor.mdx."""
    text = CURSOR_DOC.read_text(encoding="utf-8")
    match = re.search(r"cursor://anysphere\.cursor-deeplink/mcp/install\?[^)\s]*config=([A-Za-z0-9+/=]+)", text)
    assert match, "no Cursor MCP deeplink found in docs/integrations/cursor.mdx"
    encoded = match.group(1)
    try:
        decoded = base64.b64decode(encoded + "=" * (-len(encoded) % 4))
    except binascii.Error as exc:
        raise AssertionError(f"deeplink config is not valid base64: {exc}") from exc
    return json.loads(decoded)


def _json_blocks_with_mcp_servers() -> list[dict]:
    """Parse every ```json block in the Cursor doc that configures an MCP server."""
    text = CURSOR_DOC.read_text(encoding="utf-8")
    blocks = []
    for match in re.finditer(r"```json\n(.*?)```", text, re.DOTALL):
        try:
            parsed = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "mcpServers" in parsed:
            blocks.append(parsed)
    return blocks


def test_deeplink_config_has_no_static_authorization_header() -> None:
    """Issue #8090: a static Authorization header makes Cursor treat the server
    as credential-configured and never start OAuth, so the one-click install
    must ship a URL-only config."""
    config = _deeplink_config()
    server = config["mcpServers"]["mem0"]
    assert server["url"] == HOSTED_MCP_URL
    assert "headers" not in server, "deeplink config must not ship a static Authorization header"
    assert "Authorization" not in json.dumps(config)


def test_manual_cursor_config_has_no_static_authorization_header() -> None:
    """Issue #8090: the manual .cursor/mcp.json snippet must match the deeplink —
    URL only, so Cursor prompts for browser sign-in on first use."""
    blocks = _json_blocks_with_mcp_servers()
    assert blocks, "no MCP server JSON block found in docs/integrations/cursor.mdx"
    for block in blocks:
        for name, server in block["mcpServers"].items():
            assert "headers" not in server, f"manual config for {name!r} must not ship a static Authorization header"
            assert "Authorization" not in json.dumps(server)
            assert server["url"].startswith("https://mcp.mem0.ai/mcp")


def test_plugin_bundle_declares_api_key_variable_and_no_static_header() -> None:
    """Issue #8090: the Cursor plugin bundle itself must declare the API key as
    a plugin variable (so Cursor renders an input field) and must not carry a
    static Authorization header in its MCP config."""
    plugin = json.loads((HOST / ".cursor-plugin" / "plugin.json").read_text(encoding="utf-8"))
    variables = plugin.get("variables", {})
    assert "api_key" in variables.get("properties", {}), "plugin.json must declare an api_key variable"
    assert "api_key" in variables.get("required", []), "api_key must be a required plugin variable"

    mcp = json.loads((HOST / "mcp.json").read_text(encoding="utf-8"))
    for name, server in mcp["mcpServers"].items():
        assert "headers" not in server, f"plugin mcp.json for {name!r} must not ship a static Authorization header"
        assert "Authorization" not in json.dumps(server)
