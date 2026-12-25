"""MCP 2026 Streamable HTTP header validation and encoding."""
import base64
import re
from typing import Any

_TOKEN = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_MCP_SESSION_ID = re.compile(r'^[\x21-\x7e]{1,256}$')


def encode_value(value):
    """Encode a string so it is unambiguous and safe as an HTTP field value."""
    if not isinstance(value, str):
        raise ValueError('Header value must be a string')
    if (value != value.strip(' \t') or any((ord(c) < 32 and c != '\t') or ord(c) > 126 for c in value)
            or (value.startswith('=?base64?') and value.endswith('?='))):
        return '=?base64?' + base64.b64encode(value.encode('utf-8')).decode('ascii') + '?='
    return value


def header_paths(schema):
    """Return validated (argument path, field name, type) annotations."""
    if not isinstance(schema, dict):
        raise ValueError('Invalid tool schema')
    entries: list[tuple[tuple[str, ...], str, str]] = []
    names: set[str] = set()
    stack: list[tuple[Any, tuple[str, ...], bool, bool]] = [(schema, (), True, False)]
    count = 0
    while stack:
        node, path, reachable, is_property = stack.pop()
        count += 1
        if count > 10000 or len(path) > 32:
            raise ValueError('Tool schema exceeds bounds')
        if isinstance(node, dict):
            if 'x-mcp-header' in node:
                name, kind = node['x-mcp-header'], node.get('type')
                if (not reachable or not is_property or not isinstance(name, str) or not _TOKEN.fullmatch(name)
                        or kind not in ('string', 'integer', 'boolean') or name.lower() in names):
                    raise ValueError('Invalid MCP header annotation')
                names.add(name.lower())
                entries.append((path, name, kind))
            for key, child in node.items():
                if key == 'properties' and isinstance(child, dict) and reachable:
                    for prop, sub in child.items():
                        if not isinstance(prop, str):
                            raise ValueError('Invalid property')
                        stack.append((sub, path + (prop,), True, True))
                elif key not in ('x-mcp-header', 'default', 'examples', 'example', 'const', 'enum'):
                    stack.append((child, path + (str(key),), False, False))
        elif isinstance(node, list):
            for index, child in enumerate(node):
                stack.append((child, path + (str(index),), False, False))
    return entries


def argument_headers(paths, arguments):
    result = {}
    for path, name, kind in paths:
        value = arguments
        for component in path:
            if not isinstance(value, dict) or component not in value:
                value = None
                break
            value = value[component]
        if value is None:
            continue
        if kind == 'string' and isinstance(value, str):
            text = value
        elif kind == 'boolean' and isinstance(value, bool):
            text = 'true' if value else 'false'
        elif kind == 'integer' and isinstance(value, int) and not isinstance(value, bool) and abs(value) <= 2**53 - 1:
            text = str(value)
        else:
            raise ValueError('Invalid MCP header argument')
        result['Mcp-Param-' + name] = encode_value(text)
    return result
