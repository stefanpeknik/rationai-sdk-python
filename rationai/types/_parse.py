"""Checks shared by the parsers of model-service's JSON responses."""

from __future__ import annotations

from typing import Any


type JsonValue = (
    bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None
)


def mapping(value: object, name: str) -> dict[str, Any]:
    """Require a JSON object.

    Args:
        value: The decoded JSON value.
        name: What it is, for the error message.

    Returns:
        The object.

    Raises:
        ValueError: If the value is not an object with string keys.
    """
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be an object")
    return value


def string(values: dict[str, Any], name: str) -> str:
    """Require a non-empty string field.

    Args:
        values: The object holding the field.
        name: The field's name.

    Returns:
        The string.

    Raises:
        ValueError: If the field is missing, empty or not a string.
    """
    value = values.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def optional_string(values: dict[str, Any], name: str) -> str | None:
    """Require a non-empty string field or null.

    Args:
        values: The object holding the field.
        name: The field's name.

    Returns:
        The string, or None when the field is null or missing.

    Raises:
        ValueError: If the field is neither null nor a non-empty string.
    """
    if values.get(name) is None:
        return None
    return string(values, name)


def strings(values: dict[str, Any], name: str) -> list[str]:
    """Require a list of strings.

    Args:
        values: The object holding the field.
        name: The field's name.

    Returns:
        The strings.

    Raises:
        ValueError: If the field is not a list of strings.
    """
    value = values.get(name)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be a list of strings")
    return value


def ensure_json(value: object, name: str) -> None:
    """Require a value made only of JSON types.

    Args:
        value: The value.
        name: What it is, for the error message.

    Raises:
        ValueError: If the value holds anything else.
    """
    if value is None or isinstance(value, bool | int | float | str):
        return
    if isinstance(value, list):
        for item in value:
            ensure_json(item, name)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            ensure_json(item, name)
        return
    raise ValueError(f"{name} must contain only JSON-compatible values")
