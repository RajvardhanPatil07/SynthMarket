"""Check the hosted and local UI's static contract without a frontend toolchain."""

from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

from fastapi.testclient import TestClient

from synthmarket.api import create_app

STATIC = Path(__file__).resolve().parents[1] / "synthmarket" / "static"


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.tabs: list[dict[str, str | None]] = []
        self.references: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.ids.append(str(values["id"]))
        if values.get("role") == "tab":
            self.tabs.append(values)
        if tag == "use" and values.get("href"):
            self.references.append(str(values["href"]))


def test_redesigned_pages_preserve_tabs_and_unique_controls():
    for name, count in (("research.html", 10), ("index.html", 8)):
        parser = PageParser()
        parser.feed((STATIC / name).read_text())
        assert len(parser.ids) == len(set(parser.ids))
        assert len(parser.tabs) == count
        assert sum(tab.get("aria-selected") == "true" for tab in parser.tabs) == 1
        for tab in parser.tabs:
            assert tab["aria-controls"] in parser.ids
        for reference in parser.references:
            asset, fragment = reference.split("#", 1)
            root = ElementTree.parse(STATIC / asset.removeprefix("/static/")).getroot()
            assert any(element.get("id") == fragment for element in root.iter())


def test_hosted_design_assets_serve_with_correct_media_types():
    client = TestClient(create_app())
    for asset, mime in (
        ("brand.svg", "image/svg+xml"),
        ("icons.svg", "image/svg+xml"),
        ("demo-fixture.svg", "image/svg+xml"),
        ("ibm-plex-sans-latin.woff2", "font/woff2"),
        ("tabler-LICENSE.txt", "text/plain"),
        ("ibm-plex-OFL.txt", "text/plain"),
    ):
        response = client.get(f"/static/assets/{asset}")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(mime)
        assert response.content


def test_inspectable_close_series_tracks_demo():
    from synthmarket.research import sample_market

    client = TestClient(create_app())
    bars = client.get("/api/research/fixture").json()
    closes = sample_market()["Close"]
    assert len(bars) == len(closes) == 420
    for (day, price), (timestamp, close) in zip(bars, closes.items(), strict=True):
        assert day == timestamp.date().isoformat()
        assert abs(price - close / closes.iloc[0] * 100) < 1e-10
