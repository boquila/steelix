"""Run the generated JS and Wasm in Chromium without starting a file server."""

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["cpu", "webgpu"])
    args = parser.parse_args()
    build = Path("target") / args.backend
    flags = []
    if args.backend == "webgpu":
        flags = ["--enable-unsafe-webgpu"]
        if sys.platform == "win32":
            flags.append("--use-angle=d3d11")
        elif sys.platform == "linux":
            flags.extend(
                [
                    "--enable-features=Vulkan",
                    "--use-angle=swiftshader",
                    "--use-vulkan=swiftshader",
                ]
            )

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=flags, channel="msedge" if sys.platform == "win32" else None
        )
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda msg: print(msg.type, msg.text, flush=True))
        origin = "http://localhost/"
        page.route(
            origin,
            lambda route: route.fulfill(
                content_type="text/html", body="<title>Steelix</title>"
            ),
        )
        files = {
            path.name: (path, mime)
            for path, mime in [
                (build / "steelix_web.js", "text/javascript"),
                (build / "steelix_web_bg.wasm", "application/wasm"),
                (Path("tests/fixtures/linear.onnx"), "application/octet-stream"),
                (Path("web/two_outputs.onnx"), "application/octet-stream"),
                (Path("tests/fixtures/identity.onnx"), "application/octet-stream"),
            ]
        }

        def serve(route):
            path, mime = files[route.request.url.removeprefix(origin)]
            route.fulfill(path=path, content_type=mime)

        page.route(origin + "*.*", serve)
        page.goto(origin)
        page.evaluate(Path("web/test.js").read_text(), args.backend)
        page.wait_for_function("window.result !== undefined", timeout=60000)
        result = page.evaluate("window.result")
        browser.close()
        if errors or result != "passed":
            raise RuntimeError(f"{result} {errors}")
        print(f"Chromium {args.backend} passed")


if __name__ == "__main__":
    main()
