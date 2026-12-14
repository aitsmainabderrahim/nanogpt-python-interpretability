"""Opt-in Chromium tests. Run with NANOGPT_BROWSER=msedge, chrome or chromium."""
import os

import pytest

from src.bertviz_visualization import SessionTrace, official
from src.registry import REGISTRY
from src.studio import MODEL_LABELS

pytestmark = pytest.mark.skipif(not os.environ.get("NANOGPT_BROWSER"),
                               reason="Define NANOGPT_BROWSER for browser tests")


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        args = ["--disable-gpu", "--disable-crash-reporter", "--single-process"] if os.getenv("NG_SINGLE") else []
        instance = pw.chromium.launch(channel=os.environ["NANOGPT_BROWSER"], headless=True, args=args)
        yield instance
        instance.close()


@pytest.fixture(scope="module")
def page(browser):
    page = browser.new_page(viewport={"width": 1380, "height": 900})
    page.set_default_timeout(12000)
    # Give sandboxed srcdoc frames a real parent origin even when offline.
    url = "http://127.0.0.1:7899/fixture"
    page.route(url, lambda route: route.fulfill(content_type="text/html", body="<html></html>"))
    page.goto(url)
    yield page
    page.close()


def check_view(frame, kind, cls, tokens=None):
    from playwright.sync_api import expect

    layers, heads = cls.shape[1:3]
    expect(frame.locator("#bv-status")).to_have_attribute("data-ready", kind)
    expect(frame.locator("#vis svg").first).to_be_visible()
    expect(frame.locator("#vis line").first).to_be_attached()
    if kind == "head":
        expect(frame.locator("#layer option")).to_have_count(layers)
        frame.locator("#layer").select_option(str(layers - 1))
        expect(frame.locator(".headAttention")).to_have_count(heads)
        labels = frame.locator("#left text")
        expect(labels.first).to_be_visible()
        if tokens:
            assert labels.all_text_contents() == tokens
        labels.first.hover()
        boxes = frame.locator('svg rect[width="20"][height="20"]')
        expect(boxes).to_have_count(heads)
        first = boxes.first
        color = first.get_attribute("fill")
        first.click()
        assert first.get_attribute("fill") != color
        first.click()
        assert first.get_attribute("fill") == color
    else:
        expect(frame.locator(".attn_background")).to_have_count(layers * heads)
        frame.locator("#attn_background_0_0 ~ rect").last.click()
        expect(frame.locator(".detail").first).to_be_visible()
        expect(frame.locator(".token").first).to_be_visible()
        if tokens:
            assert tokens[0] in frame.locator("svg text").all_text_contents()


@pytest.mark.parametrize("cls", REGISTRY.values())
@pytest.mark.parametrize("kind", ["head", "model"])
def test_offline_render(page, cls, kind):
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    page.context.set_offline(True)
    trace = SessionTrace().get(cls.name, "def f(x):\n    return x + 1", 24)
    page.set_content(official(trace, kind))
    check_view(page.frame_locator("iframe"), kind, cls, trace.tokens)
    assert not errors, errors
    assert not any(url.startswith("http") for url in requests)


@pytest.mark.parametrize("kind", ["head", "model"])
def test_javascript_failure(page, kind):
    trace = SessionTrace().get(next(iter(REGISTRY)), "x = 123", 12)
    html = official(trace, kind)
    broken = html.replace("callback(...deps.map", "throw Error(); callback(...deps.map")
    assert broken != html
    page.set_content(broken)
    frame = page.frame_locator("iframe")
    frame.locator("canvas").first.wait_for()
    assert "locale personnalisée" in frame.locator("#bv-status").inner_text()


def test_gradio(page):
    from playwright.sync_api import expect
    from app import demo, theme, css

    page.context.set_offline(False)
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    _, url, _ = demo.launch(server_name="127.0.0.1", theme=theme, css=css,
                            js="() => document.body.classList.add('dark')", prevent_thread_lock=True)
    try:
        page.goto(url, wait_until="domcontentloaded")
        page.locator("#run").wait_for(state="visible", timeout=30000)
        page.evaluate("window.__studio_marker = 'alive'")

        for idx, (key, cls) in enumerate(REGISTRY.items()):
            label = MODEL_LABELS[key]
            if idx > 0:
                page.get_by_role("tab", name="Génération de code").click()
                page.get_by_label("Modèle actif").click()
                page.get_by_role("option", name=label).click()
                expect(page.locator(f'section.specs[aria-label="{label}"]')).to_be_visible()
                expect(page.locator(".diagnostic")).to_have_count(0)
                expect(page.locator("iframe")).to_have_count(0, timeout=10000)
                expect(page.locator("#heatmap img")).to_have_count(0, timeout=10000)

            page.get_by_role("button", name="Entier").click()
            page.locator("#run").click(timeout=30000)
            page.locator(".diagnostic").first.wait_for(timeout=120000)
            assert label in page.locator(".diagnostic").first.inner_text()
            page.get_by_text("Explorer l’attention", exact=False).first.click()

            page.get_by_role("tab", name="Attention Heatmap").click()
            hm_img = page.locator("#heatmap img")
            hm_img.wait_for(state="visible", timeout=30000)
            src_before = hm_img.get_attribute("src")
            assert src_before and hm_img.evaluate("el => el.naturalWidth > 0")
            page.get_by_role("combobox", name="Couche").click()
            page.get_by_role("option", name="Couche 1").click()
            expect(hm_img).not_to_have_attribute("src", src_before, timeout=15000)

            for kind in ("head", "model"):
                title = kind.title() + " View"
                page.get_by_role("tab", name=title, exact=False).click()
                page.get_by_role("button", name="Afficher " + title).click()
                check_view(page.frame_locator("iframe:visible"), kind, cls)

            page.get_by_role("tab", name="Neuron View", exact=False).click()
            page.get_by_role("button", name="Afficher Neuron View").click()
            neuron_frame = page.frame_locator("iframe:visible")
            neuron_frame.locator("#readout").wait_for(state="visible", timeout=15000)
            readout1 = neuron_frame.locator("#readout").inner_text()
            assert "Q·K / √" in readout1 and "Attention =" in readout1
            neuron_frame.locator("select").nth(3).select_option("1")
            assert neuron_frame.locator("#readout").inner_text() != readout1

        local_chk = page.get_by_label("Forcer les vues locales sans BertViz")
        local_chk.check()
        page.get_by_role("tab", name="Head View", exact=False).click()
        expect(page.locator("iframe:visible")).to_have_count(0, timeout=10000)
        page.get_by_role("button", name="Afficher Head View").click()
        page.frame_locator("iframe:visible").locator("canvas").first.wait_for(state="visible", timeout=15000)
        local_chk.uncheck()

        page.get_by_role("tab", name="Comparaison des modèles").click()
        expect(page.locator(".compare table")).to_be_visible()
        page.get_by_role("button", name="Comparer les trois modèles").click()
        page.wait_for_function("() => document.querySelectorAll('.diagnostic').length >= 3", timeout=180000)

        assert page.evaluate("window.__studio_marker") == "alive"
        assert not errors, errors
    finally:
        demo.close()
