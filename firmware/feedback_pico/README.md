# Feedback Pico 2W

Target hardware:

- Raspberry Pi Pico 2W
- DRV2605L haptic driver over I2C

The Pi runtime sends HTTP `POST` requests containing JSON like:

```json
{"label": "filler", "pattern": "short", "confidence": 0.82, "timestamp_seconds": 12.5}
```

V1 pattern mapping:

- `filler`: short buzz
- `silence_long`: double buzz
- `speech`: no buzz
- `noise`: no buzz
