import pytest

from poppy_agent._mcp_headers import argument_headers, encode_value, header_paths


def test_nested_values_and_safe_header_encoding():
    schema = {'type': 'object', 'properties': {'filters': {'type': 'object', 'properties': {
        'region': {'type': 'string', 'x-mcp-header': 'Region'},
        'page': {'type': 'integer', 'x-mcp-header': 'Page'},
        'open': {'type': 'boolean', 'x-mcp-header': 'Open'}}}}}
    headers = argument_headers(header_paths(schema), {'filters': {'region': '北', 'page': 2, 'open': False}})
    assert headers == {'Mcp-Param-Region': '=?base64?5YyX?=', 'Mcp-Param-Page': '2', 'Mcp-Param-Open': 'false'}
    assert encode_value('=?base64?literal?=') == '=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?='
    assert encode_value(' padded ') == '=?base64?IHBhZGRlZCA=?='


@pytest.mark.parametrize('schema', [
    {'type': 'object', 'properties': {'a': {'type': 'number', 'x-mcp-header': 'A'}}},
    {'type': 'object', 'properties': {'a': {'type': 'string', 'x-mcp-header': 'bad\n'}}},
    {'type': 'object', 'properties': {'a': {'type': 'string', 'x-mcp-header': 'A'}, 'b': {'type': 'string', 'x-mcp-header': 'a'}}},
    {'type': 'object', 'properties': {'a': {'items': {'type': 'string', 'x-mcp-header': 'A'}}}},
    {'type': 'object', 'allOf': [{'properties': {'a': {'type': 'string', 'x-mcp-header': 'A'}}}]},
])
def test_invalid_annotations_rejected(schema):
    with pytest.raises(ValueError): header_paths(schema)


def test_null_missing_and_invalid_values():
    paths = header_paths({'properties': {'v': {'type': 'integer', 'x-mcp-header': 'Value'}}})
    assert argument_headers(paths, {}) == argument_headers(paths, {'v': None}) == {}
    for value in (True, 2**53, 1.5, '1'):
        with pytest.raises(ValueError): argument_headers(paths, {'v': value})


def test_example_and_default_values_are_data_not_schema():
    schema = {'type': 'object', 'properties': {'note': {'type': 'object', 'default': {'x-mcp-header': 'not-an-annotation'},
              'examples': [{'x-mcp-header': 'also-data'}]}}}
    assert header_paths(schema) == []
