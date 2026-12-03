"""Send a command to the running dashboard:  python -m bridge_live.ctl plan"""
import sys
import urllib.error
import urllib.request

from . import settings


def send(text, port=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port or settings.load()['web_port']}/api/command",
                                 text.encode(), {"X-Bridge": "ctl"})
    return urllib.request.urlopen(req, timeout=10).read().decode()


if __name__ == "__main__":
    try:
        print(send(" ".join(sys.argv[1:]) or "help"))
    except urllib.error.URLError:
        sys.exit("The dashboard is not running. Start it: sudo systemctl start bridge-dashboard")
