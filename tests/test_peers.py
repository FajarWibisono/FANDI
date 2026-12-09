from __future__ import annotations

from fandi import peers


def test_peer_map_resolves_sector():
    result = peers.peer_list("ADRO.JK", sector="Energy")
    assert result
    assert "ADRO.JK" not in result
    assert all(ticker.endswith(".JK") for ticker in result)


def test_peer_map_resolves_industry_alias():
    result = peers.peer_list("BBCA.JK", sector="Financial Services",
                             industry="Banks—Regional")
    assert result
    assert "BBCA.JK" not in result


def test_unknown_sector_returns_empty():
    assert peers.peer_list("XXXX.JK", sector="Tidak Ada") == []


def test_resolve_group():
    mapping = peers.load_peer_map()
    assert peers._resolve_group("Energy", "Coal", mapping) == "Energy"
    assert peers._resolve_group("Financial Services", "Banks—Regional", mapping) == "Financial Services"
