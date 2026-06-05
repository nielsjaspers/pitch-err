# Recording Pico 2W

Target hardware:

- Raspberry Pi Pico 2W
- INMP441 microphone over I2S

The Python runtime expects 16 kHz mono signed 16-bit PCM packets over UDP. Keep WiFi credentials outside git, for example in a local `secrets.py` or board-specific settings file that is not committed.
