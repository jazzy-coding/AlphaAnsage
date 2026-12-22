import alphaansage


def test_version_is_exposed() -> None:
    assert isinstance(alphaansage.__version__, str)
    assert alphaansage.__version__
