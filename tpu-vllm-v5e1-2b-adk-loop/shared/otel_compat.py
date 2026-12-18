"""Monkey patch: opentelemetry-api 1.46 renamed get_logger's keywords (instrumenting_module_name -> name,
instrumenting_library_version -> version); google-adk 2.16.0 still passes the old ones at import time and fails
with TypeError. Imported by the package __init__ before anything imports google.adk."""

import functools

import opentelemetry._logs as _logs

_RENAMED = {"instrumenting_module_name": "name", "instrumenting_library_version": "version"}


def _accept_old_keywords(fn):
    @functools.wraps(fn)
    def get_logger(*args, **kwargs):
        for old, new in _RENAMED.items():
            if old in kwargs:
                kwargs[new] = kwargs.pop(old)
        return fn(*args, **kwargs)

    return get_logger


if "instrumenting_module_name" not in _logs.get_logger.__code__.co_varnames:
    _logs.get_logger = _accept_old_keywords(_logs.get_logger)
