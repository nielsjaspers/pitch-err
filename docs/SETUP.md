# Setup

This is the end-to-end setup for training or running the live filler detector with a
Pico 2 W, INMP441 microphone, and DRV2605L haptic motor.

## Prerequisites

- Python 3.11 or newer.
- `uv` for the Python project environment.
- `mpremote` on your shell `PATH` for copying firmware to the Pico. Run `mpremote`
  directly, not through `uv`.
- A Raspberry Pi Pico 2 W running MicroPython.
- An INMP441 microphone and DRV2605L haptic driver wired as described in
  `firmware/recording_pico/README.md`.
- The local PodcastFillers dataset at `data/raw/PodcastFillers/` if you want to build
  manifests or train models.

## Python Environment

For evaluation, file inference, live inference, and tests:

```bash
uv sync --extra dev
```

Training needs Torch and scikit-learn:

```bash
uv sync --extra dev --extra train
```

The project exposes these commands through `pyproject.toml`:

```text
filler-manifest
filler-train
filler-evaluate
filler-infer-file
filler-infer-live
```

## Dataset And Model

Build the manifest from the local PodcastFillers checkout:

```bash
uv run filler-manifest \
  --dataset-root data/raw/PodcastFillers \
  --output data/processed/manifest.csv
```

Train a quick smoke-test model:

```bash
uv run filler-train \
  --manifest data/processed/manifest.csv \
  --output models/filler_cnn.pt \
  --limit 256 \
  --epochs 1
```

For live inference, use the model path you actually trained or copied into `models/`.
The examples below use `models/longer_filler_cnn.pt` because that is the current README
example, but the CLI only requires `--model` to point at a TorchScript model file.

## Pico Configuration

Copy the example config and edit it locally:

```bash
cp firmware/recording_pico/secrets.example.py firmware/recording_pico/secrets.py
```

`secrets.py` is ignored by git. The default config uses AP mode:

```python
WIFI_MODE = "ap"
AP_SSID = "filler-pico"
AP_PASSWORD = "change-me-123"
AP_IP = "192.168.4.1"
AUDIO_TARGET_IP = "192.168.4.255"
AUDIO_TARGET_PORT = 5005
CONTROL_PORT = 5006
```

With those defaults, the Pico creates the `filler-pico` Wi-Fi network, broadcasts audio
to UDP port `5005`, and listens for feedback on UDP port `5006`.

The haptic defaults match the firmware wiring:

```python
HAPTIC_ENABLED = True
HAPTIC_I2C_ID = 0
HAPTIC_SDA_PIN = 4
HAPTIC_SCL_PIN = 5
HAPTIC_I2C_FREQ = 400_000
DRV2605_ADDR = 0x5A
HAPTIC_MUTE_TAIL_MS = 40
```

Set `HAPTIC_ENABLED = False` if you want to run the audio path without the DRV2605L
connected. `HAPTIC_MUTE_TAIL_MS` controls how long the firmware keeps discarding audio
after each haptic segment, which helps flush motor noise from the I2S buffer.

## Copy Firmware To The Pico

Use `mpremote` directly:

```bash
mpremote connect auto fs cp firmware/recording_pico/secrets.py :secrets.py
mpremote connect auto fs cp firmware/recording_pico/main.py :main.py
mpremote connect auto reset
```

Open the serial console when you need the Pico IP, I2S status, haptic status, or packet
counts:

```bash
mpremote connect auto repl
```

On boot, the firmware starts Wi-Fi, starts UDP control on `CONTROL_PORT`, initializes the
DRV2605L if present, and starts I2S audio streaming.

## Verify The Pico Path

Join the `filler-pico` Wi-Fi network from the laptop. In AP mode, the laptop should have
a `192.168.4.x` address:

```bash
ifconfig en0
```

Check firmware status over UDP:

```bash
uv run python scripts/pico_udp_control.py status
```

Capture a short WAV from the Pico:

```bash
uv run python scripts/capture_udp_wav.py --seconds 5 --output tmp/pico-capture.wav
```

If the command reports zero packets, the host is not receiving UDP audio. Check that the
laptop is on the Pico network and that `AUDIO_TARGET_IP`/`AUDIO_TARGET_PORT` match the
host listener.

Trigger feedback manually:

```bash
uv run python scripts/pico_udp_control.py filler
uv run python scripts/pico_udp_control.py silence_long
```

`filler` triggers two strong short buzzes. `silence_long` triggers one longer, softer
buzz. While the haptic motor is active, the firmware keeps draining I2S and discards
those frames instead of streaming them, so the host does not receive motor vibration.

## Run Live Inference

Start live inference after the laptop is receiving Pico audio:

```bash
uv run filler-infer-live \
  --model models/longer_filler_cnn.pt \
  --listen-host 0.0.0.0 \
  --listen-port 5005 \
  --feedback-url udp://192.168.4.1:5006
```

Live inference uses 16 kHz mono PCM16 UDP audio, 1 second windows, and a default 0.5
second hop. Runtime events use these defaults:

```text
filler threshold: 0.6
filler cooldown: 1.0 seconds
long-silence minimum: 1.0 seconds
long-silence repeat: 3.0 seconds
```

Override them with `--filler-threshold`, `--filler-cooldown-seconds`,
`--silence-min-duration-seconds`, `--silence-repeat-seconds`, or `--hop-seconds`.
