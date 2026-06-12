# Recording Pico 2 W

For the full laptop-to-Pico setup, see `../../docs/SETUP.md`. This file is the
firmware-specific reference.

Target hardware:

- Raspberry Pi Pico 2W
- INMP441 microphone over I2S
- DRV2605L haptic driver over I2C

This firmware streams microphone audio to the host and handles feedback on the Pico's
onboard LED plus a DRV2605L-driven haptic motor.

The host runtime expects 16 kHz mono signed 16-bit PCM packets over UDP. The host sends
filler feedback with UDP control packets to the same Pico. HTTP is left as a debug path,
but live feedback should use UDP.

## Wiring

Use the current wiring:

| INMP441 | Pico 2 W |
| --- | --- |
| VDD | 3V3(OUT), pin 36 |
| GND | GND, pin 33 |
| L/R | GND, pin 33 |
| WS | GP27, pin 32 |
| SCK | GP26, pin 31 |
| SD | GP22, pin 29 |

`L/R` tied to ground selects the left channel. The MicroPython I2S receiver is configured
as mono, so it reads the left channel.

| DRV2605L | Pico 2 W |
| --- | --- |
| VIN | 3V3(OUT), pin 36 |
| GND | GND |
| SDA | GP4, pin 6 |
| SCL | GP5, pin 7 |

Feedback patterns:

- `filler`: two strong short buzzes
- `silence_long`: one longer, softer buzz

While the haptic motor is active, the firmware keeps draining I2S but discards those
audio frames instead of streaming them. This keeps the audio driver alive while preventing
motor vibration from being sent to the host.

## Network mode

The default `secrets.example.py` uses AP mode. The Pico creates a Wi-Fi network, the host
joins it, and the Pico broadcasts audio to `192.168.4.255:5005`.

That is the easiest laptop demo path because the Pico does not need your home Wi-Fi:

1. Copy `secrets.example.py` to `secrets.py`.
2. Keep `WIFI_MODE = "ap"` for the first test.
3. Copy the firmware with `mpremote`.
4. Join the `filler-pico` Wi-Fi network from the laptop.
5. Start the host receiver.

On macOS, verify that you are actually on the Pico network before capturing audio:

```bash
ifconfig en0
```

For AP mode, `en0` must show a `192.168.4.x` address. If it still shows your home
network address, the laptop is not on the Pico network and the WAV capture will receive
zero packets.

For a future Raspberry Pi 5 hotspot, switch to station mode:

```python
WIFI_MODE = "sta"
WIFI_SSID = "filler-host"
WIFI_PASSWORD = "change-me-123"
AUDIO_TARGET_IP = "192.168.4.1"
```

Use the host's real hotspot IP for `AUDIO_TARGET_IP`.

## Copy with mpremote

Do not commit `secrets.py`; it is ignored by git.

```bash
cp firmware/recording_pico/secrets.example.py firmware/recording_pico/secrets.py
```

Edit `firmware/recording_pico/secrets.py`, then copy the files to the Pico. Run
`mpremote` directly:

```bash
mpremote connect auto fs cp firmware/recording_pico/secrets.py :secrets.py
mpremote connect auto fs cp firmware/recording_pico/main.py :main.py
mpremote connect auto reset
```

Open the serial output when you need the Pico IP or status logs:

```bash
mpremote connect auto repl
```

## Verify audio before live inference

After the laptop joins the Pico Wi-Fi network, capture a short WAV:

```bash
uv run python scripts/capture_udp_wav.py --seconds 5 --output tmp/pico-capture.wav
```

Open or play `tmp/pico-capture.wav`. If this file is silent, clipped, or noisy, fix the
firmware/wiring path before tuning the model.

## Run live inference

In AP mode, the Pico live feedback URL is:

```text
udp://192.168.4.1:5006
```

Check the Pico firmware status over UDP from the laptop after joining `filler-pico`:

```bash
uv run python scripts/pico_udp_control.py status
```

Trigger feedback through the legacy `blink` command:

```bash
uv run python scripts/pico_udp_control.py blink
```

Trigger the filler haptic pattern directly over UDP:

```bash
uv run python scripts/pico_udp_control.py filler
```

Trigger the long-silence haptic pattern directly over UDP:

```bash
uv run python scripts/pico_udp_control.py silence_long
```

Run:

```bash
uv run filler-infer-live \
  --model models/longer_filler_cnn.pt \
  --listen-host 0.0.0.0 \
  --listen-port 5005 \
  --feedback-url udp://192.168.4.1:5006
```

The debug HTTP endpoints still exist at `http://192.168.4.1/status` and
`http://192.168.4.1/blink`, but they are less reliable during audio streaming because TCP
handshakes are heavier on the Pico.
