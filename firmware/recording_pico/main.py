import gc
import network
import select
import socket
import time
from machine import I2S, Pin

try:
    import secrets
except ImportError:
    raise RuntimeError("Copy secrets.example.py to secrets.py and edit it for this board")


SAMPLE_RATE = 16_000
CHUNK_MS = 10
SAMPLES_PER_CHUNK = SAMPLE_RATE * CHUNK_MS // 1000
I2S_BYTES_PER_SAMPLE = 4
PCM_BYTES_PER_SAMPLE = 2
I2S_READ_BYTES = SAMPLES_PER_CHUNK * I2S_BYTES_PER_SAMPLE
PCM_PACKET_BYTES = SAMPLES_PER_CHUNK * PCM_BYTES_PER_SAMPLE

I2S_ID = getattr(secrets, "I2S_ID", 0)
I2S_SCK_PIN = getattr(secrets, "I2S_SCK_PIN", 26)
I2S_WS_PIN = getattr(secrets, "I2S_WS_PIN", 27)
I2S_SD_PIN = getattr(secrets, "I2S_SD_PIN", 22)
I2S_IBUF_BYTES = getattr(secrets, "I2S_IBUF_BYTES", 16_384)

AUDIO_TARGET_IP = getattr(secrets, "AUDIO_TARGET_IP", "192.168.4.255")
AUDIO_TARGET_PORT = getattr(secrets, "AUDIO_TARGET_PORT", 5005)
CONTROL_PORT = getattr(secrets, "CONTROL_PORT", 5006)
HTTP_PORT = getattr(secrets, "HTTP_PORT", 80)

BLINK_MS = getattr(secrets, "BLINK_MS", 120)
WIFI_CONNECT_TIMEOUT_MS = getattr(secrets, "WIFI_CONNECT_TIMEOUT_MS", 15_000)

audio_status = "starting"
audio_packets = 0


def wlan_interface(name, fallback):
    if hasattr(network.WLAN, name):
        return getattr(network.WLAN, name)
    return getattr(network, fallback)


def configure_wifi_power(wlan):
    if hasattr(network.WLAN, "PM_NONE"):
        try:
            wlan.config(pm=network.WLAN.PM_NONE)
        except (OSError, ValueError):
            pass


def wait_for_station_link(wlan):
    deadline = time.ticks_add(time.ticks_ms(), WIFI_CONNECT_TIMEOUT_MS)
    while not wlan.isconnected():
        if time.ticks_diff(deadline, time.ticks_ms()) <= 0:
            raise RuntimeError("Wi-Fi connection timed out")
        time.sleep_ms(100)


def start_wifi():
    mode = getattr(secrets, "WIFI_MODE", "ap").lower()

    if mode == "ap":
        ap_ip = getattr(secrets, "AP_IP", "192.168.4.1")
        ap = network.WLAN(wlan_interface("IF_AP", "AP_IF"))
        ap.active(False)
        try:
            ap.config(
                ssid=getattr(secrets, "AP_SSID", "filler-pico"),
                key=getattr(secrets, "AP_PASSWORD", "change-me-123"),
            )
        except TypeError:
            ap.config(
                essid=getattr(secrets, "AP_SSID", "filler-pico"),
                password=getattr(secrets, "AP_PASSWORD", "change-me-123"),
            )
        ap.active(True)
        ap.ifconfig((ap_ip, "255.255.255.0", ap_ip, "0.0.0.0"))
        print("wifi mode: ap")
        print("pico ip:", ap.ifconfig()[0])
        return ap

    if mode == "sta":
        wlan = network.WLAN(wlan_interface("IF_STA", "STA_IF"))
        wlan.active(True)
        configure_wifi_power(wlan)
        wlan.connect(secrets.WIFI_SSID, secrets.WIFI_PASSWORD)
        wait_for_station_link(wlan)
        print("wifi mode: sta")
        print("pico ip:", wlan.ifconfig()[0])
        return wlan

    raise RuntimeError("WIFI_MODE must be 'ap' or 'sta'")


class Blinker:
    def __init__(self):
        self.led = Pin("LED", Pin.OUT)
        self.off_at = time.ticks_ms()
        self.led.off()

    def trigger(self):
        self.led.on()
        self.off_at = time.ticks_add(time.ticks_ms(), BLINK_MS)

    def poll(self):
        if time.ticks_diff(time.ticks_ms(), self.off_at) >= 0:
            self.led.off()


def start_feedback_server(ip_address):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_REUSEADDR"):
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", HTTP_PORT))
    server.listen(1)
    server.setblocking(False)
    poller = select.poll()
    poller.register(server, select.POLLIN)
    print("feedback url: http://{}:{}/blink".format(ip_address, HTTP_PORT))
    return server, poller


def start_control_socket(ip_address):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", CONTROL_PORT))
    sock.setblocking(False)
    print("control url: udp://{}:{}".format(ip_address, CONTROL_PORT))
    return sock


def request_path(request):
    try:
        return request.split(b" ", 2)[1]
    except IndexError:
        return b"/"


def respond(conn, status, body):
    conn.send(
        (
            "HTTP/1.1 {}\r\n"
            "Content-Type: text/plain\r\n"
            "Content-Length: {}\r\n"
            "Connection: close\r\n"
            "\r\n"
            "{}"
        ).format(status, len(body), body)
    )


def poll_feedback(server, poller, blinker):
    global audio_packets, audio_status
    for sock, _event in poller.poll(0):
        if sock is not server:
            continue
        try:
            conn, _addr = server.accept()
        except OSError:
            return
        try:
            conn.settimeout(0.05)
            request = conn.recv(512)
            path = request_path(request)
            if path in (b"/blink", b"/buzz"):
                blinker.trigger()
                respond(conn, "200 OK", "blink\n")
            elif path == b"/status":
                respond(
                    conn,
                    "200 OK",
                    "audio_status={} audio_packets={}\n".format(audio_status, audio_packets),
                )
            else:
                respond(conn, "404 Not Found", "not found\n")
        except OSError:
            pass
        finally:
            conn.close()


def poll_control(sock, blinker):
    global audio_packets, audio_status
    while True:
        try:
            data, addr = sock.recvfrom(512)
        except OSError:
            return

        if b"status" in data:
            sock.sendto(
                "audio_status={} audio_packets={}\n".format(
                    audio_status,
                    audio_packets,
                ).encode(),
                addr,
            )
        elif b"blink" in data or b"filler" in data or b"short" in data:
            blinker.trigger()


def start_i2s():
    return I2S(
        I2S_ID,
        sck=Pin(I2S_SCK_PIN),
        ws=Pin(I2S_WS_PIN),
        sd=Pin(I2S_SD_PIN),
        mode=I2S.RX,
        bits=32,
        format=I2S.MONO,
        rate=SAMPLE_RATE,
        ibuf=I2S_IBUF_BYTES,
    )


def int32_le_to_pcm16_le(source, target, byte_count):
    out_index = 0
    for index in range(0, byte_count, 4):
        value = (
            source[index]
            | (source[index + 1] << 8)
            | (source[index + 2] << 16)
            | (source[index + 3] << 24)
        )
        if value & 0x80000000:
            value -= 0x100000000

        sample = value >> 16
        if sample > 32767:
            sample = 32767
        elif sample < -32768:
            sample = -32768

        target[out_index] = sample & 0xFF
        target[out_index + 1] = (sample >> 8) & 0xFF
        out_index += 2
    return out_index


def start_audio_socket():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if hasattr(socket, "SO_BROADCAST"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    return sock


def run():
    global audio_packets, audio_status
    wlan = start_wifi()
    ip_address = wlan.ifconfig()[0]
    server, poller = start_feedback_server(wlan.ifconfig()[0])
    control_sock = start_control_socket(ip_address)
    blinker = Blinker()
    i2s = None
    try:
        i2s = start_i2s()
        audio_status = "streaming"
        print("i2s status: streaming")
    except Exception as exc:
        audio_status = "i2s_error:{}".format(type(exc).__name__)
        print("i2s status:", audio_status, exc)
    audio_sock = start_audio_socket()
    audio_target = (AUDIO_TARGET_IP, AUDIO_TARGET_PORT)
    raw_audio = bytearray(I2S_READ_BYTES)
    pcm_packet = bytearray(PCM_PACKET_BYTES)
    last_report = time.ticks_ms()

    print("audio target: {}:{}".format(AUDIO_TARGET_IP, AUDIO_TARGET_PORT))

    try:
        while True:
            poll_control(control_sock, blinker)
            poll_feedback(server, poller, blinker)

            if i2s is not None:
                read_count = i2s.readinto(raw_audio)
                if read_count and read_count > 0:
                    packet_size = int32_le_to_pcm16_le(raw_audio, pcm_packet, read_count)
                    audio_sock.sendto(memoryview(pcm_packet)[:packet_size], audio_target)
                    audio_packets += 1
            else:
                time.sleep_ms(20)

            poll_control(control_sock, blinker)
            poll_feedback(server, poller, blinker)
            blinker.poll()

            now = time.ticks_ms()
            if time.ticks_diff(now, last_report) >= 5_000:
                print("audio_status:", audio_status, "audio_packets:", audio_packets)
                audio_packets = 0
                last_report = now
                gc.collect()
    finally:
        if i2s is not None:
            i2s.deinit()
        server.close()
        control_sock.close()
        audio_sock.close()


run()
