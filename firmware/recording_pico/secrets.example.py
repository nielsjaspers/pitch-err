WIFI_MODE = "ap"

# AP mode: the Pico creates this network and broadcasts audio to the laptop.
AP_SSID = "filler-pico"
AP_PASSWORD = "change-me-123"
AP_IP = "192.168.4.1"

# STA mode: the Pico joins a host-created hotspot or router.
WIFI_SSID = "filler-host"
WIFI_PASSWORD = "change-me-123"

# In AP mode, keep the broadcast address unless you want to target one host.
# In STA mode, set this to the host's IP on that Wi-Fi network.
AUDIO_TARGET_IP = "192.168.4.255"
AUDIO_TARGET_PORT = 5005

CONTROL_PORT = 5006
HTTP_PORT = 80

HAPTIC_ENABLED = True
HAPTIC_I2C_ID = 0
HAPTIC_SDA_PIN = 4
HAPTIC_SCL_PIN = 5
HAPTIC_I2C_FREQ = 400_000
DRV2605_ADDR = 0x5A
HAPTIC_MUTE_TAIL_MS = 40
