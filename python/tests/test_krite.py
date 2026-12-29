from importlib import import_module


def test_extension_loads():
    assert import_module("krite").__version__
