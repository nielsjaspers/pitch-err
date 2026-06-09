import time
from machine import I2S, Pin


def test_i2s(*, i2s_id, bits, fmt, seconds=3):
    ready = False

    def callback(_i2s):
        nonlocal ready
        ready = True

    print("test", "id", i2s_id, "bits", bits, "format", fmt)
    i2s = I2S(
        i2s_id,
        sck=Pin(26),
        ws=Pin(27),
        sd=Pin(22),
        mode=I2S.RX,
        bits=bits,
        format=fmt,
        rate=16_000,
        ibuf=16_384,
    )
    i2s.irq(callback)
    buf = bytearray(1024)
    deadline = time.ticks_add(time.ticks_ms(), seconds * 1000)
    reads = 0
    bytes_read = 0
    nonzero = 0
    callbacks = 0
    try:
        while time.ticks_diff(deadline, time.ticks_ms()) > 0:
            if ready:
                callbacks += 1
                ready = False
            count = i2s.readinto(buf)
            if count and count > 0:
                reads += 1
                bytes_read += count
                for value in memoryview(buf)[:count]:
                    if value:
                        nonzero += 1
                        break
            time.sleep_ms(2)
    finally:
        i2s.deinit()
    print(
        "result",
        "reads",
        reads,
        "bytes",
        bytes_read,
        "nonzero_reads",
        nonzero,
        "callbacks",
        callbacks,
    )


for i2s_id in (0, 1):
    for bits in (16, 32):
        for fmt in (I2S.MONO, I2S.STEREO):
            try:
                test_i2s(i2s_id=i2s_id, bits=bits, fmt=fmt)
            except Exception as exc:
                print("error", "id", i2s_id, "bits", bits, "format", fmt, type(exc).__name__, exc)
