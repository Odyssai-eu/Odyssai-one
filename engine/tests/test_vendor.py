def test_vendored_think_module_exposes_the_think_logic():
    """engine/vendor/think.py est un fichier source : la logique think s'importe seule."""
    from vendor import think

    for name in ("_should_filter_think", "_seed_in_think", "_split_think_stream", "_flush_think_stream"):
        assert callable(getattr(think, name))
    state = {"in_think": True, "carry": ""}
    visible, reasoning = think._split_think_stream("a</think>b", state)
    tail_visible, tail_reasoning = think._flush_think_stream(state)
    assert (visible + tail_visible, reasoning + tail_reasoning) == ("b", "a")
