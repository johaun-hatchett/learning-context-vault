from lcv.experimental.social.example import load_personalization_retention


def test_personalization_retention_loads():
    pack = load_personalization_retention()
    assert len(pack["contexts"]) == 10
    assert pack["monads"].shape == (10, 22)
    assert pack["dyads"].shape == (10, 10, 22)
