# Feedback Pico

The current setup does not use separate feedback-only firmware. Audio capture and
feedback now live together in `firmware/recording_pico/main.py`.

Use `../recording_pico/README.md` for firmware-specific wiring and `../../docs/SETUP.md`
for the full setup flow.

Current feedback is sent over UDP to the recording Pico:

- `filler`: onboard LED plus two strong short haptic buzzes
- `silence_long`: onboard LED plus one longer, softer haptic buzz
