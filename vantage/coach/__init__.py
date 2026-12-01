"""The calibration coach: automatic calibration driven from a phone or tablet beside the car (a PWA).

The Jetson (or a laptop on the car's network) runs the server with the project; the phone opens its page. The
cameras stay on the machine they are wired to: the phone shows each one's live view with the coverage the coach
wants, what to do next, the solve's figures and gates, and applies an accepted result to the project file (one undo
step, the file backed up as it was first opened). The tablet can also show the ChArUco board on its own screen.

    vantage --coach-server PROJECT.vantage [--host 0.0.0.0] [--port 8770] [--cert C --key K]
    python -m vantage.coach PROJECT.vantage …

The page and its API are in server.py; the page itself (HTML, CSS, JS, service worker) in web/.
"""
