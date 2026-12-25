"""Checks the phone side of the molecular viewer without a phone: see docs/molecular_viewer.md.

    python tools/molecular_viewer/check_phone.py <config> <out> [--preset ninja-release] [--versions std,hybrid,...]

First it talks to the server as an intruder and as a wrong program would. Then it opens the real page in Chrome, with
the size of a phone and simulated fingers, through a network that it can cut or slow down. Everything stays in this
computer: Tailscale is not used. Needs Chrome or Edge, Pillow and numpy. Holds the GPU lock while it runs.
"""
import argparse, base64, collections, csv, io, json, os, queue, random, re, shutil, socket, statistics, struct, subprocess, tempfile, threading, time
import urllib.error, urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
LOCK = Path(r"D:\Users\Escritorio\.rs-gpu-lock")
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
PORT, NETWORK, DEBUG = 18765, 18766, 18767
WIDTH, HEIGHT, DENSITY = 393, 873, 2.75

rows = []


def check(name, ok, value=""):
    rows.append((name, int(bool(ok)), value))
    print(f"{'ok ' if ok else 'BAD'} {name:44} {value}", flush=True)
    return ok


def wait(condition, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        value = condition()
        if value:
            return value
        time.sleep(0.03)
    return None


class Socket:
    """The little of WebSocket that this needs. Texts and images arrive in a thread."""

    def __init__(self, port, path="/ws", origin=None, host=None):
        self.link = socket.create_connection(("127.0.0.1", port), 10)
        host = host or f"127.0.0.1:{port}"
        lines = [f"GET {path} HTTP/1.1", f"Host: {host}", "Upgrade: websocket", "Connection: Upgrade", "Sec-WebSocket-Version: 13",
                 "Sec-WebSocket-Key: " + base64.b64encode(os.urandom(16)).decode()]
        if origin:
            lines.append("Origin: " + origin)
        self.link.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            got = self.link.recv(1)
            if not got:
                break
            head += got
        self.status = int(head.split()[1]) if head else 0
        self.texts, self.binary, self.closed, self.lock = queue.Queue(), queue.Queue(), None, threading.Lock()
        self.link.settimeout(None)
        if self.status == 101:
            threading.Thread(target=self.read, daemon=True).start()

    def exactly(self, count):
        data = b""
        while len(data) < count:
            got = self.link.recv(min(count - len(data), 1 << 20))
            if not got:
                raise OSError("closed")
            data += got
        return data

    def read(self):
        message, kind = b"", 0
        try:
            while True:
                first, length = self.exactly(2)
                length &= 127
                if length > 125:
                    length = struct.unpack(">H" if length == 126 else ">Q", self.exactly(2 if length == 126 else 8))[0]
                data, code = self.exactly(length), first & 15
                if code == 8:
                    self.closed = struct.unpack(">H", data[:2])[0] if len(data) > 1 else 1005
                    return
                if code == 9:
                    self.frame(10, data)
                if code > 7:
                    continue
                kind, message = code or kind, message + data
                if first & 128:
                    self.texts.put(message.decode()) if kind == 1 else self.binary.put(message)
                    message = b""
        except OSError:
            self.closed = self.closed or 1006

    def frame(self, code, data):
        size = len(data)
        head = bytes([128 | code]) + (bytes([128 | size]) if size < 126 else bytes([254]) + struct.pack(">H", size) if size < 65536
                                      else bytes([255]) + struct.pack(">Q", size))
        mask = os.urandom(4)
        key = np.frombuffer((mask * (size // 4 + 1))[:size], np.uint8)
        with self.lock:
            self.link.sendall(head + mask + (np.frombuffer(data, np.uint8) ^ key).tobytes())

    def send(self, message):
        self.frame(1, (message if isinstance(message, str) else json.dumps(message)).encode())

    def next(self, kind, seconds=5, **fields):
        """The next text of a type, forgetting the others."""
        end = time.time() + seconds
        while time.time() < end:
            try:
                message = json.loads(self.texts.get(timeout=0.1))
            except queue.Empty:
                if self.closed:
                    return None
                continue
            if message.get("type") == kind and all(message.get(k) == v for k, v in fields.items()):
                return message
        return None

    def close(self):
        self.link.close()


class Network:
    """A wire between the browser and the viewer that can be cut (nothing passes) or made slow."""

    def __init__(self):
        self.cut, self.rate = False, 0.0
        self.server = socket.create_server(("127.0.0.1", NETWORK))
        self.links = []
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        while True:
            try:
                near, _ = self.server.accept()
                far = socket.create_connection(("127.0.0.1", PORT), 5)
                far.settimeout(None)
            except OSError:
                continue
            # A small buffer, so that what is slow is the wire and not a memory that hides it.
            near.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16384)
            far.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16384)
            self.links += [near, far]
            mine, other = str(NETWORK).encode(), str(PORT).encode()
            threading.Thread(target=self.carry, args=(near, far, mine, other, False), daemon=True).start()
            threading.Thread(target=self.carry, args=(far, near, other, mine, True), daemon=True).start()

    def carry(self, source, target, old, new, slow):
        try:
            while data := source.recv(8192):
                while self.cut:
                    time.sleep(0.02)
                if slow and self.rate:
                    time.sleep(len(data) * 8 / self.rate)
                if data[:4] in (b"GET ", b"HTTP"):  # the server only accepts its own address
                    data = data.replace(b":" + old, b":" + new)
                target.sendall(data)
        except OSError:
            pass
        for link in (source, target):
            try:
                link.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class VideoWire:
    """The same for the packets of the video: they are lost instead of waiting. The page is told to call here."""

    def __init__(self):
        self.cut, self.rate, self.loss, self.target = False, 0.0, 0.0, None
        self.near, self.far = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2))
        for link in (self.near, self.far):
            link.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
            link.bind(("127.0.0.1", 0))
        self.browser, self.queue, self.free = None, collections.deque(), 0.0
        for work in (self.up, self.down, self.leave):
            threading.Thread(target=work, daemon=True).start()

    def attach(self, page):
        """Makes the call of the video again, through here."""
        page.js("send({type: 'video', value: false})")
        page.js("(() => { hangUp(); const real = handlers.offer; handlers.offer = message => {"
                "window.wirePort = Number(message.sdp.match(/a=candidate:\\S+ 1 UDP \\d+ \\S+ (\\d+)/i)[1]);"
                f"message.sdp = message.sdp.replaceAll(` ${{wirePort}} typ`, ' {self.near.getsockname()[1]} typ'); real(message); }}; }})()")
        time.sleep(0.5)
        page.js("send({type: 'video', value: true})")

    def follow(self, page):
        port = page.js("window.wirePort")
        self.target = ("127.0.0.1", port) if port else None

    def up(self):
        while True:
            try:
                data, self.browser = self.near.recvfrom(4096)
                if self.target and not self.cut:
                    self.far.sendto(data, self.target)
            except OSError:  # Windows tells here that nobody listens
                continue

    def down(self):
        while True:
            try:
                data = self.far.recv(4096)
            except OSError:
                continue
            now = time.perf_counter()
            if self.cut or random.random() < self.loss:
                continue
            if self.rate:
                if self.free > now + 0.25:  # the memory of a router, that is full
                    continue
                self.free = max(self.free, now) + len(data) * 8 / self.rate
                self.queue.append((self.free, data))
            elif self.browser:
                self.near.sendto(data, self.browser)

    def leave(self):
        while True:
            while self.queue and self.queue[0][0] <= time.perf_counter():
                self.near.sendto(self.queue.popleft()[1], self.browser)
            time.sleep(0.001)


class Viewer:
    def __init__(self, build, args, log):
        self.lines, self.log = [], open(log, "w", encoding="utf8", errors="replace")
        self.process = subprocess.Popen([str(build / "bin/molecular_viewer/molecular_viewer.exe"), "--phone", "--phone-only-here", "--minimized", "--phone-port",
                                         str(PORT), *args], cwd=build, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        threading.Thread(target=self.read, daemon=True).start()
        self.link = wait(lambda: next((l.split()[1] for l in self.lines if l.startswith("[phone] http")), None), 120)

    def read(self):
        for line in self.process.stdout:
            line = line.decode("utf8", "replace").rstrip()
            self.lines.append(line)
            self.log.write(line + "\n")
            self.log.flush()

    def key(self):
        return self.link.split("#")[1]

    def end(self):
        self.process.terminate()
        self.process.wait(20)


def enter(key="", device=""):
    link = Socket(PORT, origin=f"http://127.0.0.1:{PORT}")
    link.send({"type": "hello", "protocol": 2, "key": key, "device": device})
    return link, link.next("welcome", 4)


def intruder(viewer):
    """What must be refused, and what must work after refusing it."""
    def get(path, headers):
        try:
            return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", headers=headers), timeout=5).status
        except urllib.error.HTTPError as error:
            return error.code

    check("page.own_address", get("/", {}) == 200)
    check("page.other_host", get("/", {"Host": "evil.example"}) == 403, "403")
    check("page.other_files", get("/../CMakeLists.txt", {}) == 404 and get("/assets/config/scene_config.json", {}) == 404, "404")
    for name, origin, host in (("other_origin", "https://evil.example", None), ("no_origin", None, None),
                               ("other_port", "http://127.0.0.1:1", None), ("other_host", f"http://127.0.0.1:{PORT}", "evil.example")):
        link = Socket(PORT, origin=origin, host=host)
        check("socket." + name, link.status == 403, link.status)
        link.close()
    for name, key in (("wrong_key", "0" * 32), ("empty_key", "")):
        link, welcome = enter(key)
        wait(lambda: link.closed)
        check("enter." + name, not welcome and link.closed == 4001, link.closed)
    key = viewer.key()
    first, welcome = enter(key)
    check("enter.good_key", welcome)
    device = welcome["device"]
    again, second = enter(key)
    wait(lambda: again.closed)
    check("enter.used_key", not second and again.closed == 4001 and not first.closed, again.closed)

    options = first.next("options")["list"]
    ids = [option["id"] for option in options]
    hidden = [i for i in ids if i.split(".")[0] in ("scene", "grid", "geometry", "benchmark") or i in ("outofcore.data_dir", "viewer.vsync", "camera.x")]
    check("options.offered", len(ids) > 10 and not hidden, f"{len(ids)} options")
    for name, option, value in (("out_of_range", "camera.fov", "500"), ("not_a_number", "camera.fov", "nan"), ("a_text", "camera.fov", "abc"),
                                ("bad_choice", "viewer.version", "../x"), ("unknown", "view.nothing", "1"),
                                ("a_path", "scene.file", "C:/Windows/win.ini"), ("a_folder", "outofcore.data_dir", "C:/"),
                                ("copies", "scene.copies_x", "4000"), ("block_memory", "outofcore.max_block_pool_slots", "4000000")):
        first.send({"type": "set", "id": option, "value": value})
        answer = first.next("err", 3, id=option)
        check("set." + name, answer, answer and answer["text"])
    time.sleep(3)
    for name, message in (("unknown_order", {"type": "run", "id": "x"}), ("unknown_command", {"type": "command", "id": "quit"}),
                          ("scene_out_of_list", {"type": "open", "scene": 9999}), ("scene_as_path", {"type": "open", "scene": "C:/x.pdb"}),
                          ("tap_outside", {"type": "tap", "x": 5, "y": 0, "twice": False}),
                          ("watch_not_a_number", {"type": "watch", "received": "x", "lost": 0, "frames": 0})):
        first.send(message)
        answer = first.next("err", 3)
        check("order." + name, answer, answer and answer["text"])
    first.send({"type": "video", "value": True})
    offer = first.next("offer", 5)
    listens = re.findall(r"a=candidate:\S+ 1 UDP \d+ (\S+) \d+ typ (\w+)", offer["sdp"], re.I) if offer else []
    check("video.only_this_address", listens == [("127.0.0.1", "host")], listens)
    for name, sdp in (("nonsense", "hello"), ("too_long", "v=0\r\n" + "a=x\r\n" * 7000)):
        first.send({"type": "answer", "sdp": sdp})
        answer = first.next("err", 3)
        check("video.answer_" + name, answer, answer and answer["text"])
    first.send({"type": "video", "value": False})
    first.send({"type": "set", "id": "camera.fov", "value": "50"})
    check("set.good", first.next("ok", 3, id="camera.fov"))
    changed = first.next("values", 3)
    check("set.good_arrives", changed and changed["values"].get("camera.fov") == "50", changed and changed["values"])
    time.sleep(4)
    for i in range(60):
        first.send({"type": "set", "id": "camera.fov", "value": str(50 + i % 5)})
    time.sleep(1)
    refused = accepted = 0
    while not first.texts.empty():
        kind = json.loads(first.texts.get())["type"]
        refused, accepted = refused + (kind == "err"), accepted + (kind == "ok")
    check("limit.orders", 15 <= accepted <= 30 and refused >= 30, f"{accepted} of 60 accepted")

    second, welcome = enter(device=device)
    wait(lambda: first.closed)
    check("enter.known_device", welcome and first.closed == 4002, f"the other one: {first.closed}")
    for i in range(25):
        try:
            second.send("{]" * 3)
        except OSError:
            break
    wait(lambda: second.closed, 5)
    check("limit.wrong_messages", second.closed == 1008, second.closed)
    third, _ = enter(device=device)
    try:
        third.send('{"type":"' + "x" * 70000 + '"}')
    except OSError:
        pass
    wait(lambda: third.closed, 5)
    check("limit.long_message", third.closed == 1009, third.closed)
    third.close()
    silent, welcome = enter(device=device)
    start = time.time()
    wait(lambda: silent.closed, 15)
    check("limit.silence", silent.closed and 6 < time.time() - start < 12, f"{time.time() - start:.1f} s")
    check("alive.after_all", viewer.process.poll() is None and get("/", {}) == 200)
    return device


class Page:
    """The real page, in a browser without a window."""

    def __init__(self, link, device, folder):
        browser = next(b for b in BROWSERS if Path(b).exists())
        self.profile = tempfile.mkdtemp(prefix="viewer_phone_")
        self.process = subprocess.Popen([browser, "--headless=new", f"--remote-debugging-port={DEBUG}", f"--user-data-dir={self.profile}", "--no-first-run",
                                         "--no-default-browser-check", f"--remote-allow-origins=http://127.0.0.1:{DEBUG}", "about:blank"],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.folder, self.count, self.errors = folder, 0, []

        def target():
            try:
                pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{DEBUG}/json", timeout=2))
                return next(p["webSocketDebuggerUrl"] for p in pages if p["type"] == "page")
            except (OSError, StopIteration):
                return None
        url = wait(target, 30)
        self.link = Socket(DEBUG, "/" + url.split("/", 3)[3], origin=f"http://127.0.0.1:{DEBUG}")
        for domain in ("Page", "Runtime", "Log"):
            self.call(domain + ".enable")
        self.turned(False)
        self.call("Emulation.setTouchEmulationEnabled", enabled=True, maxTouchPoints=5)
        if device:
            self.call("Page.addScriptToEvaluateOnNewDocument", source=f"localStorage.device ??= '{device}'")
        self.call("Page.navigate", url=link)

    def turned(self, wide):
        size = (HEIGHT, WIDTH) if wide else (WIDTH, HEIGHT)
        self.call("Emulation.setDeviceMetricsOverride", width=size[0], height=size[1], deviceScaleFactor=DENSITY, mobile=True)

    def call(self, method, **params):
        self.count += 1
        self.link.send({"id": self.count, "method": method, "params": params})
        end = time.time() + 30
        while time.time() < end:
            message = json.loads(self.link.texts.get(timeout=30))
            if message.get("method") in ("Runtime.exceptionThrown", "Log.entryAdded"):
                self.errors.append(json.dumps(message["params"])[:400])
            if message.get("id") == self.count:
                if "error" in message:
                    raise RuntimeError(message["error"])
                return message["result"]

    def js(self, code):
        result = self.call("Runtime.evaluate", expression=code, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")

    def touch(self, kind, *points):
        self.call("Input.dispatchTouchEvent", type="touch" + kind, touchPoints=[{"x": x, "y": y, "id": i} for i, (x, y) in enumerate(points)])

    def tap(self, x, y):
        self.touch("Start", (x, y))
        self.touch("End")

    def press(self, selector):
        """A tap in the middle of a control, so that whatever covers it is noticed."""
        place = self.js(f"(() => {{ const e = document.querySelector({json.dumps(selector)}); e.scrollIntoView({{block: 'center'}});"
                        "const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()")
        self.tap(*place)
        time.sleep(0.2)  # the browser makes the click a little later

    def drag(self, start, end, seconds=0.5, steps=30):
        """Every argument is a list with a place for each finger."""
        self.touch("Start", *start)
        for i in range(1, steps + 1):
            t = i / steps
            self.touch("Move", *[(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for a, b in zip(start, end)])
            time.sleep(seconds / steps)
        time.sleep(0.15)  # stopped: if not, the browser takes the next tap to stop the impulse
        self.touch("Move", *end)
        self.touch("End")

    def picture(self, name):
        data = base64.b64decode(self.call("Page.captureScreenshot", format="png")["data"])
        (self.folder / (name + ".png")).write_bytes(data)
        return Image.open(io.BytesIO(data)).convert("RGB")

    def image(self):
        """What the canvas shows, once the complete image is there."""
        self.sharp()
        data = self.js("canvas.toDataURL('image/png')").split(",")[1]
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")).astype(int)

    def sharp(self, seconds=20):
        time.sleep(0.6)
        return wait(lambda: self.js("!!shown && shown.width === status.width && shown.height === status.height && performance.now() - (window.quiet ??= 0) > 0"), seconds)

    def end(self):
        self.process.terminate()
        self.process.wait(20)
        time.sleep(0.5)
        shutil.rmtree(self.profile, ignore_errors=True)


def different(a, b):
    return 1.0 if a.shape != b.shape else float((np.abs(a - b).max(2) > 24).mean())


def moving(page, name, limit, seconds=4.0, settle=0.0):
    """Moves a finger and says how long the images took to follow it."""
    middle = (WIDTH / 2, HEIGHT / 2)
    if settle:
        page.drag([middle], [(middle[0] + 150, middle[1])], settle, int(settle * 40))
    page.js("numbers.delay.length = 0; window.first = numbers.total; window.since = performance.now()")
    page.drag([middle], [(middle[0] - 150, middle[1])], seconds, int(seconds * 40))
    delay, count = page.js("numbers.delay"), page.js("(numbers.total - first) / ((performance.now() - since) / 1000)")
    how = "video" if page.js("numbers.video") else f"images, level {page.js('numbers.level') + 1} of 6"
    late = sorted(delay)[int(len(delay) * 0.95)] if delay else 0
    check(name, delay and statistics.median(delay) < limit,
          f"{statistics.median(delay or [0]):.0f} ms median, {late:.0f} ms p95, {count:.0f} images/s, {how}, {page.js('numbers.size')}")
    return count


def live(page, wire):
    """The video, through a network that loses packets instead of making them wait."""
    talking = "!!call && call.connectionState === 'connected' && numbers.video"
    page.press("#fit")
    time.sleep(1)
    wire.attach(page)
    if not check("video.connects", wait(lambda: (wire.follow(page), page.js(talking))[1], 15)):
        return
    middle = (WIDTH / 2, HEIGHT / 2)
    page.drag([middle], [(middle[0] + 100, middle[1])], 6.0, 240)
    still = page.image()
    page.touch("Start", middle)
    page.touch("Move", (middle[0] + 20, middle[1]))
    for i in range(20):
        page.touch("Move", (middle[0] + 20 + i % 2 * 0.5, middle[1]))
        time.sleep(0.03)
    check("video.shows_what_moves", page.js("canvas.classList.contains('clear')"), page.js("numbers.size"))
    video = np.asarray(page.picture("10_video")).astype(int)
    page.touch("End")
    # The corner is background, and it must have the same color in both ways.
    corner = [np.median(image[image.shape[0] * 3 // 4 - 10:image.shape[0] * 3 // 4 + 10, 4:24].reshape(-1, 3), 0) for image in (still, video)]
    check("video.same_colors", np.abs(corner[0] - corner[1]).max() <= 6, [list(map(int, c)) for c in corner])
    after = page.image()
    check("video.complete_image_after", after is not None and not page.js("canvas.classList.contains('clear')"))

    view = page.js("status.back")
    page.js("for (const id of ['back', 'fit']) channel.send(JSON.stringify({type: 'command', id})); channel.send('x'.repeat(5000)); channel.send('{')")
    time.sleep(0.5)
    check("video.channel_only_gestures", different(after, page.image()) < 0.002 and page.js("status.back") == view)

    for name, rate, loss, limit in (("free", 0, 0, 100), ("20_mbps", 20e6, 0, 150), ("10_mbps", 10e6, 0, 150), ("2_mbps", 2e6, 0, 300),
                                    ("loses_3_percent", 0, 0.03, 150)):
        wire.rate, wire.loss = rate, loss
        moving(page, "video." + name, limit, 5.0, 8.0)
    wire.rate = wire.loss = 0
    # Its packets do not pass, but the page does.
    wire.cut = True
    page.drag([middle], [(middle[0] + 150, middle[1])], 5.0, 200)
    check("video.cut_goes_to_images", not page.js("numbers.video"))
    moving(page, "video.images_instead", 150)
    wire.cut = False
    check("video.comes_back", wait(lambda: (wire.follow(page), page.js(talking))[1], 30))
    moving(page, "video.works_after", 100, 4.0, 2.0)


def person(page, network, versions, wire=None):
    connected = "status.control === true && !!shown"
    if not check("page.connects", wait(lambda: page.js(connected), 30)):
        return
    check("page.key_leaves_address", page.js("location.hash") == "")
    page.sharp()
    size = page.js("[shown.width, shown.height, canvas.width, canvas.height]")
    check("image.size_of_phone", abs(size[0] / size[1] - size[2] / size[3]) < 0.01, size)
    first = page.image()
    page.picture("1_inicio")
    check("image.has_something", first.std() > 5, f"deviation {first.std():.1f}")

    middle = (WIDTH / 2, HEIGHT / 2)
    page.js("numbers.delay.length = 0")
    page.drag([middle], [(middle[0] + 120, middle[1] + 60)], 1.0, 60)
    turned = page.image()
    delay = page.js("numbers.delay")
    check("gesture.turn", different(first, turned) > 0.02, f"{different(first, turned):.1%} different")
    check("gesture.delay", delay and statistics.median(delay) < 150, f"median {statistics.median(delay):.0f} ms, n {len(delay)}")
    page.drag([(150, 400), (240, 470)], [(90, 350), (300, 520)])
    near = page.image()
    check("gesture.pinch", different(turned, near) > 0.02, f"{different(turned, near):.1%} different")
    page.drag([(150, 400), (240, 400)], [(180, 480), (270, 480)])
    moved = page.image()
    check("gesture.move", different(near, moved) > 0.02, f"{different(near, moved):.1%} different")

    page.press("#fit")
    time.sleep(0.8)
    whole = page.image()
    page.press("#back")
    time.sleep(0.8)
    returned = page.image()
    check("button.see_all", different(moved, whole) > 0.02, f"{different(moved, whole):.1%} different")
    # The same place but for the rounding of the way back, which moves some edges.
    check("button.previous_view", different(moved, returned) < 0.01, f"{different(moved, returned):.2%} different from before")
    page.press("#fit")
    time.sleep(0.8)

    # To an atom: the place with something that is nearest to the middle.
    image = page.image()
    background = image[2, 2]
    ys, xs = np.nonzero(np.abs(image - background).max(2) > 40)
    nearest = np.argmin((xs - image.shape[1] / 2) ** 2 + (ys - image.shape[0] / 2) ** 2)
    x, y = xs[nearest] / DENSITY, ys[nearest] / DENSITY
    page.tap(x, y)
    text = wait(lambda: page.js("status.selection.join(' | ')"), 5)
    check("tap.selects", text and ("tomo" in text or "nlace" in text), text)
    time.sleep(0.6)
    page.picture("2_atomo")
    before = page.image()
    page.tap(x, y)
    time.sleep(0.12)
    page.tap(x, y)
    time.sleep(1.2)
    after = page.image()
    page.picture("3_ir_al_atomo")
    # Beside the middle, in case that the version draws the mark there.
    center = after[after.shape[0] // 2 - 20:after.shape[0] // 2 + 20, after.shape[1] // 2 - 20:after.shape[1] // 2 + 20]
    check("double_tap.goes", different(before, after) > 0.02 and (np.abs(center - background).max(2) > 30).mean() > 0.9,
          f"{different(before, after):.1%} different, something in the middle")
    if page.js("!document.querySelector('#selection').hidden"):
        page.press("#deselect")
        check("button.deselect", wait(lambda: page.js("status.selection.length === 0"), 5))

    # Options with the fingers
    page.press("#open")
    page.press("[data-tab=look]")
    time.sleep(0.3)
    page.image()
    check("sheet.image_beside", page.js("status.height / status.width < 1.2"), page.js("[status.width, status.height]"))
    page.picture("4_aspecto")
    old = page.js("values['view.outlines']")
    page.press("#o-view\\.outlines")
    check("option.box", wait(lambda: page.js("values['view.outlines']") != old, 5), f"{old} -> {page.js('values[`view.outlines`]')}")
    page.press("[data-tab=scene]")
    time.sleep(0.3)
    page.picture("5_escena")
    page.press("#content .row button")
    check("option.undo", wait(lambda: page.js("values['view.outlines']") == old, 5))
    page.press("[data-tab=look]")
    bar = page.js("(() => { const r = document.querySelector('#o-camera\\\\.fov'); r.scrollIntoView({block: 'center'}); const b = r.getBoundingClientRect(); return [b.x, b.y, b.width, b.height]; })()")
    page.drag([(bar[0] + bar[2] * 0.4, bar[1] + bar[3] / 2)], [(bar[0] + bar[2] * 0.75, bar[1] + bar[3] / 2)])
    fov = wait(lambda: (lambda v: v if 65 < v < 90 else None)(float(page.js("values['camera.fov']"))), 5)
    check("option.bar", fov, fov)

    page.press("[data-tab=version]")
    for version in versions:
        started = time.time()
        page.js(f"(() => {{ const s = document.querySelector('#o-viewer\\\\.version'); s.value = '{version}'; s.dispatchEvent(new Event('change')); }})()")
        ready = wait(lambda: page.js(f"values['viewer.version'] === '{version}' && document.querySelector('#message').hidden"), 120)
        took = time.time() - started
        time.sleep(0.5)
        picture = page.image()
        check("version." + version, ready and picture.std() > 5 and not page.js("status.error"), f"{took:.1f} s, {page.js('options.length')} options")
    page.picture("6_version")
    page.press("[data-tab=data]")
    time.sleep(1.2)
    page.picture("7_datos")
    page.press("#close")

    # The phone lies down
    page.turned(True)
    lying = wait(lambda: page.js("status.width > status.height"), 10)
    page.press("#open")
    page.press("[data-tab=look]")
    page.image()
    page.picture("8_acostado")
    page.press("#close")
    page.turned(False)
    check("phone.turned", lying and wait(lambda: page.js("status.width < status.height"), 10))

    # A slow network
    page.press("#fit")
    time.sleep(1)
    if wire:
        live(page, wire)
    else:
        check("images.no_video", not page.js("numbers.video || !!call"))
        for name, rate, limit in (("free", 0, 150), ("10_mbps", 10e6, 150), ("2_mbps", 2e6, 600)):
            network.rate = rate
            moving(page, "images." + name, limit, 5.0, 8.0)
        network.rate = 0

    # The Wi-Fi goes and comes back
    network.cut = True
    if wire:
        wire.cut = True
    told = wait(lambda: page.js("!document.querySelector('#message').hidden"), 12)
    page.picture("9_sin_red")
    time.sleep(4)
    network.cut = False
    if wire:
        wire.cut = False
    back = time.time()
    check("network.cut_is_told", told)
    check("network.comes_back_alone", wait(lambda: page.js("!!socket && socket.readyState === 1 && document.querySelector('#message').hidden"), 20), f"{time.time() - back:.1f} s")
    old = page.image()
    page.drag([middle], [(middle[0] + 100, middle[1])])
    check("network.works_after", different(old, page.image()) > 0.02)
    # A page that nobody sees asks for nothing.
    page.js("Object.defineProperty(document, 'hidden', {value: true, configurable: true}); document.dispatchEvent(new Event('visibilitychange'))")
    time.sleep(1)
    count = page.js("shownImage")
    page.js("send({type: 'command', id: 'back'})")
    time.sleep(1.5)
    check("hidden.no_images", page.js("shownImage") == count)
    page.js("delete document.hidden; document.dispatchEvent(new Event('visibilitychange'))")
    check("hidden.comes_back", wait(lambda: page.js("shownImage") > count, 5))
    check("computer.pace", wait(lambda: 20 < page.js("numbers.fps") < 260, 5), f"{page.js('numbers.fps')} frames/s")
    check("page.no_errors", not page.errors, page.errors[:2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("out")
    parser.add_argument("--preset", default="ninja-release")
    parser.add_argument("--versions", default="std,hybrid,optix,fst,ooc,std")
    a = parser.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build = REPO / "out/build" / a.preset
    scene = REPO / f"verification/configs/{a.config}.json"
    if not scene.exists():
        parser.error(f"{scene} does not exist")
    config = ["--config", str(scene)]
    while True:
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            print("waiting for the GPU lock", flush=True)
            time.sleep(10)
    viewer = page = None
    try:
        viewer = Viewer(build, [*config, "--ignore-measurements"], out / "viewer.log")
        check("viewer.starts", viewer.link)
        device = intruder(viewer)
        network = Network()
        for video in (True, False):  # the images have to work alone where there can be no video
            print("--- with video" if video else "--- only images", flush=True)
            if not video:
                viewer = Viewer(build, [*config, "--phone-no-video", "--ignore-measurements"], out / "viewer_images.log")
                link, welcome = enter(viewer.key())
                device = welcome["device"]
                link.close()
            folder = out / ("video" if video else "images")
            folder.mkdir(exist_ok=True)
            page = Page(f"http://127.0.0.1:{NETWORK}/", device, folder)
            person(page, network, a.versions.split(",") if video else ["hybrid"], VideoWire() if video else None)
            page.end()
            page = None
            check("viewer.no_api_errors", not any("Error de " in line for line in viewer.lines))
            viewer.end()

        # A link that nobody used in time, and the lock of a measurement.
        viewer = Viewer(build, [*config, "--phone-minutes", "0.03", "--ignore-measurements"], out / "viewer_key.log")
        time.sleep(3)
        link, welcome = enter(viewer.key())
        wait(lambda: link.closed)
        check("enter.old_key", not welcome and link.closed == 4001, link.closed)
        viewer.end()
        viewer = Viewer(build, config, out / "viewer_lock.log")
        link, welcome = enter(viewer.key())
        text = link.next("busy", 5)
        check("measurement.viewer_waits", text and "midiendo" in text["text"] and link.binary.empty(), text and text["text"])
        viewer.end()
    finally:
        if page:
            page.end()
        if viewer and viewer.process.poll() is None:
            viewer.end()
        LOCK.rmdir()
    with open(out / "phone.csv", "w", newline="", encoding="utf8") as file:
        csv.writer(file).writerows([("check", "ok", "value"), *rows])
    bad = sum(1 for row in rows if not row[1])
    print(f"{len(rows)} checks, failed {bad}")
    raise SystemExit(bad > 0)


if __name__ == "__main__":
    main()
