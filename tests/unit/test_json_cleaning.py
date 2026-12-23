"""
Unit tests for the extraction of JSON from the answers of the models.

Run: pytest tests/unit/test_json_cleaning.py -v
"""

import json

import pytest

from generative_ai_project.src.pipeline.json_cleaning import clean_json_output


@pytest.mark.parametrize("answer", [
    '[{"id": 1}]',
    '  \n[{"id": 1}]\n',
    '```json\n[{"id": 1}]\n```',
    'Here is the result:\n[{"id": 1}]\nLet me know!'
], ids=["plain", "with spaces", "code fence", "with text around"])
def test_array_is_found(answer):
    assert json.loads(clean_json_output(answer)) == [{"id": 1}]


@pytest.mark.parametrize("answer", [
    '{"id": 1}',
    '```json\n{"id": 1}\n```',
    '```\n{"id": 1}\n```'
], ids=["plain", "json fence", "fence without language"])
def test_object_is_found(answer):
    assert json.loads(clean_json_output(answer)) == {"id": 1}


@pytest.mark.parametrize("answer", ["", "I cannot help with that.", '[{"id": 1}', '{"id": }'])
def test_no_valid_json(answer):
    assert clean_json_output(answer) is None


def test_result_is_indented_and_readable():
    assert clean_json_output('{"text": "perch\\u00e9"}') == '{\n  "text": "perché"\n}'


def test_values_that_are_not_text():
    assert clean_json_output([1]) == '[\n  1\n]'
    assert clean_json_output({"a": 1}) == '{\n  "a": 1\n}'
    assert clean_json_output(None) == ""
