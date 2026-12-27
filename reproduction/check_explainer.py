"""Headless checks and screenshots for roll-jepa-explainer.html."""

from pathlib import Path
import json

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
URL = (ROOT / "roll-jepa-explainer.html").as_uri()
OUT = ROOT / "reproduction" / "explainer_shots"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    errors = []
    console_errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME,
            headless=True,
            args=["--no-sandbox", "--hide-scrollbars"],
        )
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.goto(URL)
        page.wait_for_timeout(500)
        page.locator("#playBtn").click()  # pause autoplay for deterministic chapter captures
        page.wait_for_timeout(100)

        results = {}
        for i in range(5):
            page.locator(f"#tab-{i}").click()
            page.wait_for_timeout(650)
            info = page.evaluate(
                """() => ({
                    stage: document.querySelector('#diagram').dataset.stage,
                    visibleNodes: [...document.querySelectorAll('#diagram .node.is-visible')].length,
                    connectedWires: [...document.querySelectorAll('#diagram .conn.is-visible')].length,
                    rollLit: document.querySelectorAll('#diagram .roll-item.roll-lit').length,
                    narrative: document.querySelector('.narrative.is-active')?.dataset.stage,
                    deployOpacity: getComputedStyle(document.querySelector('#deployView')).opacity
                })"""
            )
            results[str(i)] = info
            page.locator("#player").screenshot(path=str(OUT / f"stage{i}.png"))

        page.screenshot(path=str(OUT / "page_full.png"), full_page=True)
        desktop_overflow = page.evaluate(
            "document.documentElement.scrollWidth - document.documentElement.clientWidth"
        )

        # Exercise autoplay across the roll chapter and confirm the roll counter increments.
        page.locator("#tab-1").click()
        page.locator("#playBtn").click()
        page.wait_for_timeout(2300)
        roll_during_play = page.locator("#rollCounter").inner_text()
        page.locator("#playBtn").click()

        # Mobile sanity: the diagram scrolls inside its own rail, not the whole page.
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1)
        mobile.on("pageerror", lambda exc: errors.append("mobile: " + str(exc)))
        mobile.goto(URL)
        mobile.wait_for_timeout(500)
        mobile_overflow = mobile.evaluate(
            "document.documentElement.scrollWidth - document.documentElement.clientWidth"
        )
        mobile.screenshot(path=str(OUT / "mobile_top.png"))
        mobile.locator("#how").scroll_into_view_if_needed()
        mobile.wait_for_timeout(300)
        mobile.screenshot(path=str(OUT / "mobile_how.png"))
        browser.close()

    print("states", json.dumps(results, indent=2))
    print("roll_during_play", roll_during_play)
    print("desktop_overflow_px", desktop_overflow)
    print("mobile_overflow_px", mobile_overflow)
    print("page_errors", errors)
    print("console_errors", console_errors)
    if errors or console_errors:
        raise SystemExit(1)
    if desktop_overflow > 1 or mobile_overflow > 1:
        raise SystemExit("Horizontal page overflow detected")
    if roll_during_play == "0 / 4":
        raise SystemExit("Roll animation did not advance")


if __name__ == "__main__":
    main()
