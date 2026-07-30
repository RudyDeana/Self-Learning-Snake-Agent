"""Atomic browser actions backed by Selenium.

Every action:
- Locates an element by CSS / id / name / text / xpath
- Performs the action (navigate, click, type, submit, screenshot)
- Logs the (kind, target, args, success, screenshot_path) tuple

Designed to be testable headlessly with `selenium.webdriver.chrome.options`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from selenium import webdriver
from selenium.common.exceptions import (
    NoSuchElementException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


@dataclass
class ActionResult:
    """Atomic result returned by every action."""

    success: bool
    kind: str
    target: str
    args: dict
    error: Optional[str] = None
    screenshot_path: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "success": self.success, "kind": self.kind,
            "target": self.target, "args": self.args,
            "error": self.error,
            "screenshot": self.screenshot_path,
        }


# ----------------------------------------------------------------------- #
# Driver factory
# ----------------------------------------------------------------------- #
def build_driver(headless: bool = True, window: str = "1280,800") -> webdriver.Chrome:
    """Create a Chrome WebDriver. Falls back to Safari if Chrome isn't installed."""
    opts = Options()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument(f"--window-size={window}")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    try:
        return webdriver.Chrome(options=opts)
    except WebDriverException:
        # Fall back to headless Firefox if Chrome unavailable
        from selenium.webdriver.firefox.options import Options as FfOpts
        ff = FfOpts()
        if headless:
            ff.add_argument("--headless")
        ff.add_argument("--no-sandbox")
        return webdriver.Firefox(options=ff)


def _screenshot(driver: webdriver.Chrome, out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / f"step_{int(time.time() * 1000)}.png"
    driver.save_screenshot(str(fp))
    return str(fp)


# ----------------------------------------------------------------------- #
# Atomic actions
# ----------------------------------------------------------------------- #
def navigate(driver, url: str, out_dir: Path | None = None) -> ActionResult:
    try:
        driver.get(url)
        time.sleep(0.5)
        img = _screenshot(driver, out_dir) if out_dir else None
        return ActionResult(True, "navigate", url, {"url": url},
                            screenshot_path=img)
    except Exception as e:
        return ActionResult(False, "navigate", url, {"url": url}, error=str(e))


def _find(driver, selector: str, by: str = "css", timeout: float = 5.0):
    by_map = {"css": By.CSS_SELECTOR, "id": By.ID, "name": By.NAME,
              "xpath": By.XPATH, "tag": By.TAG_NAME, "class": By.CLASS_NAME}
    by_kind = by_map.get(by.lower(), By.CSS_SELECTOR)
    wait = WebDriverWait(driver, timeout)
    return wait.until(EC.presence_of_element_located((by_kind, selector)))


def click(driver, selector: str, by: str = "css", out_dir: Path | None = None) -> ActionResult:
    try:
        elem = _find(driver, selector, by)
        elem.click()
        time.sleep(0.3)
        img = _screenshot(driver, out_dir) if out_dir else None
        return ActionResult(True, "click", selector, {"by": by},
                            screenshot_path=img)
    except (NoSuchElementException, TimeoutException) as e:
        return ActionResult(False, "click", selector, {"by": by}, error=str(e))


def fill(driver, selector: str, text: str, by: str = "css",
         out_dir: Path | None = None) -> ActionResult:
    try:
        elem = _find(driver, selector, by)
        elem.clear()
        elem.send_keys(text)
        time.sleep(0.2)
        img = _screenshot(driver, out_dir) if out_dir else None
        return ActionResult(True, "fill", selector, {"text": text, "by": by},
                            screenshot_path=img)
    except (NoSuchElementException, TimeoutException) as e:
        return ActionResult(False, "fill", selector, {"text": text, "by": by}, error=str(e))


def submit(driver, selector: str, by: str = "css",
           out_dir: Path | None = None) -> ActionResult:
    try:
        elem = _find(driver, selector, by)
        elem.send_keys(Keys.RETURN)
        time.sleep(0.5)
        img = _screenshot(driver, out_dir) if out_dir else None
        return ActionResult(True, "submit", selector, {"by": by},
                            screenshot_path=img)
    except (NoSuchElementException, TimeoutException) as e:
        return ActionResult(False, "submit", selector, {"by": by}, error=str(e))


def screenshot(driver, out_dir: Path) -> ActionResult:
    img = _screenshot(driver, out_dir)
    return ActionResult(True, "screenshot", "", {}, screenshot_path=img)


def wait_for(driver, selector: str, by: str = "css", timeout: float = 10.0) -> ActionResult:
    try:
        _find(driver, selector, by, timeout=timeout)
        return ActionResult(True, "wait_for", selector, {"by": by, "timeout": timeout})
    except TimeoutException as e:
        return ActionResult(False, "wait_for", selector,
                            {"by": by, "timeout": timeout}, error=str(e))
