# raspi-dsp

A car audio DSP and acoustic correction system for the Raspberry Pi 5 and the RASPIAUDIO 8xIN+8xOUT HAT. The Pi runs CamillaDSP, records measurements, designs filters, and serves the web interface. Use a phone or computer on the same trusted LAN to control it. Normal operation requires no cloud service.

The project includes a mock DSP for development. Simulated results, acoustic measurements, and filter predictions are separate kinds of evidence.

## Recover after a failure or SD card replacement

Read the [recovery runbook](docs/RECOVERY_RUNBOOK.md) before enabling automatic playback. It covers backups, rebuilding the HAT, ALSA, CamillaDSP, AirPlay and web services, starting with all outputs silent, restoring accepted configurations, and rolling back.

## Get started on the Pi

Run these commands from the project root.

```sh
./script/setup.sh
./script/test.sh
./script/start.sh
```

The development system uses a Raspberry Pi 5, 64-bit Debian 13, and Python 3.13.5. You need Python 3.12 or later with `venv`. Setup creates a virtual environment in the project directory using pinned ARM64 wheels. If a local `.wheelhouse/` exists, setup uses it automatically. Development ZIPs exclude this cache. The launch, measurement, and test scripts limit numerical processing to one thread.

Open `http://<Pi-LAN-IP>:8765` in a browser on the same network. **The web interface has no authentication. Use a trusted LAN and keep the service off the public internet.**

### Run the web server at boot

Install the service once on the Pi.

```sh
sudo ./script/install-web-service.sh
```

systemd starts the server at boot and restarts it after a failure. If the service is running, skip the manual start command on port 8765.

## In-car web interface

Choose English or Japanese in the header. The browser remembers your choice. Stop measurement and Mute now remain accessible at the top of every screen.

| Screen | What you can do |
|---|---|
| Playback (再生) | Check the active signal path, mute state, filter slot, and response. |
| Measure (測定) | Capture a three-position baseline or run individual measurements and diagnostics. |
| Design (設計) | Select saved measurements, choose a target, and run [optimization and electrical verification](docs/MEASUREMENT_UI_PLAN.md). |
| Compare & history (比較・履歴) | Compare measured and predicted responses, review previous designs, restore verified candidates to slots, or [export to DDRC-24 and Dirac Live](docs/DEVICE_EXPORT.md). |
| Settings (設定) | Review device connections, routing, and speaker protection. |

Before recording, check the wiring, speaker protection, amplifier level, microphone calibration, and microphone orientation. Keep the browser open and supervise the system on site. Loss of the monitoring connection stops measurement. Move the microphone only when prompted.

Designing from saved data does not play a sweep. [Multi-session optimization](docs/ROBUST_SEARCH.md) uses compatible recordings only within their validated frequency ranges. Electrical verification uses recorded line signals and CamillaDSP file I/O. A prediction cannot establish how a new filter sounds in the car. Saving a slot and applying it to the muted DSP are separate actions.

### Optional direct Wi-Fi for a phone

Use a local terminal or an Ethernet SSH session. The following command switches `wlan0` away from the current Wi-Fi network, preserves the previous profile, and gives the AP profile priority at boot.

```sh
sudo ./script/install-car-ap.sh
```

Join **raspidsp** and open `http://10.42.0.1:8765/`. If the phone warns about missing internet access, choose to stay connected. This profile uses 2.4 GHz channel 6 and NetworkManager IPv4 sharing with DHCP and NAT. Client isolation is off. No custom firewall is added. SSH and AirPlay retain their existing authentication and service settings. With an Ethernet uplink, clients can also reach networks accessible through that uplink.

**This is an open network. Anyone within range can control the unauthenticated DSP interface and attempt to access other reachable services or machines.** Only enable it in a controlled environment. To remove it and reconnect Wi-Fi, run `sudo ./script/install-car-ap.sh remove` from a local or wired terminal.

## Project layout

| Path | Contents |
|---|---|
| `script/` | Setup, startup, simulation, tests, and ZIP packaging |
| `script/raspi_drc/` | DSP control, web server, configuration validation, measurement, and analysis |
| `script/raspi_drc/numerics/` | Sweeps, synchronization, SNR, and PEQ design |
| `config/` | Hardware and mock settings and the current mock PEQ |
| `web/` | Local HTML, CSS, and JavaScript |
| `calibration/` | UMIK-1 calibration files for 90° orientation |
| `tests/` | Regression tests |
| `docs/` | Operating instructions, handoff notes, migration plans, and hardware checklists |
| `runs/` | Local measurement results and generated artifacts |
| `AGENTS.md`, `REPORT.MD` | Development requirements and work log |

The original miniDSP files remain in `legacy/minidsp/`. The Pi runtime is self-contained.

## Resume development

Start with the [development handoff](docs/DEVELOPMENT.md). Additional documentation is primarily in Japanese.

- [Operation and deployment on the Pi](docs/OPERATION.md)
- [Migration plan](docs/MIGRATION.md)
- [Hardware verification checklist](docs/PI_CHECKLIST.md)
- [Development requirements](AGENTS.md)
- [Work log](REPORT.MD)

### Mock measurements

Use `/mock` for simulated measurements, PEQ design, A/B/A2 comparisons, and per-output PEQ editing. Run `./script/measure.sh --all` to exercise every enabled mock output in sequence. A is the protected baseline, B the candidate, and A2 the restored baseline.

The configuration defines output IDs, DAC channels, and measurement and correction bands. Per-channel results go to `runs/raspi_mock/<ID>/ch<channel>/`, with a combined `report.json` in the run directory. The simulator shares repeat analysis with USB measurements. Verify physical HAT I/O and deployment separately.

### Generate a protected CamillaDSP configuration offline

```sh
.venv/bin/python -m script.raspi_drc.camilla --protected \
  --settings config/mock_settings.json \
  --capture hw:CARD=Mock,DEV=0 --playback hw:CARD=Mock,DEV=0 \
  --output runs/camilla_preview/mock4.yml
```

This example uses fictional devices and mock protection settings. Generation leaves the live audio path unchanged. For vehicle use, check the wiring, equipment, and protection limits in `config/settings.json` before applying a configuration.

Only enabled, approved outputs are routed to the DAC. Unused channels receive zeros. RCA uses the configured physical L/R inputs and AirPlay uses stereo input. Each output uses native Butterworth high-pass and low-pass biquads. The pre-filter gain accounts for the peak protection response with a 1 dB calculation margin. The chain includes a final limiter and a 0 dB master volume ceiling.

The generator saves the configuration and manifest after [CamillaDSP 4.1.3](https://github.com/HEnquist/camilladsp/blob/v4.1.3/README.md) passes `--check`. CamillaDSP can read the JSON representation as YAML. New filter names include the Pi's local creation date in `YYYY-MM-DD` format. PEQ profile JSON records that date for exports such as `raspi-drc-peq-2026-12-21-<measurement-ID>.json`. Older undated profiles remain readable.

### Generate an isolated measurement route

```sh
.venv/bin/python -m script.raspi_drc.camilla --measurement-output out1 \
  --settings config/mock_settings.json \
  --capture hw:CARD=Loopback,DEV=1,SUBDEV=1 \
  --playback hw:CARD=Mock,DEV=0 \
  --output runs/camilla_preview/mock_measure_out1.yml
```

The left channel of the dedicated stereo input feeds only the selected physical DAC. The other seven channels receive zeros. This route bypasses normal source selection and mixing, retains speaker protection, and enforces the measurement output ceiling.

The manifest records the measurement band, starting level, calculated peak bound, and gain. Account for both gain and protection response when choosing the input amplitude. The Loopback assignment is illustrative. Verify routing, clock compensation, source isolation, level stepping, and restoration on the actual hardware.

## USB bench diagnostics

This separate development workflow assumes an existing two-channel OpenDRC CamillaDSP setup with a Sony UDA-1, Yamaha NS-10MM speakers, and a UMIK-1. Review the frequency range, output ceiling, gain increments, retry limit, and time budget in `config/usb_level_test.json`. Keep the amplifier volume fixed and supervise the test in person.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m script.raspi_drc.usb_level_check --channel 1 --confirmed
```

The test starts at the initial level and increases it in steps only after detecting a reliable acoustic response. It stops on abnormal output, microphone input, acoustic gain, or background noise, or if it reaches the ceiling without sufficient SNR. Signals, recordings, and step results go to `runs/hardware_check/level_*`. The resulting level applies only to the tested band and microphone position.

### USB frequency response

Check the existing DSP routes, meters, devices, and calibration. For the first bench measurement use only the left near-field position. Verify the 90° orientation and matching calibration for UMIK-1 7129322. The bench workflow also supports right near-field and listening positions.

The following parameters belong to the USB bench configuration in `config/usb_measurement.json` and `config/usb_level_test.json`.

| Parameter | Bench setting |
|---|---|
| Level search | 200–12,000 Hz, starting at −30 dBFS with 5 dB steps and a 0 dBFS signal ceiling |
| Measurement | Two 8-second sweeps per output |
| Cumulative playback limit | 73 seconds |
| Final DSP peak ceiling | −30 to 0 dBFS in 5 dB steps, default 0 dBFS. Values above −30 dBFS require additional confirmation. |

The reference FIR, predicted protected peaks, and selected ceiling constrain the input level. Each waveform must retain 3 dB of output headroom before playback. The audition ceiling is set by `filter_trial_output_limit_dbfs`. These revised bench levels still require hardware validation.

The existing DSP configuration stays in place during measurement. Only bands that pass synchronization, SNR, and repeatability checks are displayed. Raw audio, quality results, and responses are stored under `runs/usb_measurement/`.

After measuring both sides at the listening position, use Design candidate (候補を設計) in the USB workflow or run `.venv/bin/python -m script.raspi_drc.usb_design <measurement-ID>`. A separate Pi process searches the common usable bands for cut-based PEQ and compares measured, target, and predicted responses against a fixed reference. Results go to `candidate.json`. Prediction thresholds come from `config/settings.json`. Hardware acceptance requires trial application and remeasurement.

### Three-position USB design

Measure left and right outputs separately at the center, then at equal offsets to the left and right. Keep the amplifier volume, wiring, microphone orientation, and acquisition settings constant. Confirm playback at each position.

In the USB PEQ candidate history (PEQ補正候補), select three completed measurements and choose Design from three positions (3点の候補を設計). DSP configuration, FIR coefficients, calibration hashes, and measurement conditions must match. The search uses bands shared by both sides, all positions, and all repeats, preserving gaps between valid intervals.

The center run's `candidate.json` contains the result. Review the average response and predicted error at each position. Older center recordings without configuration hashes are suitable for single-position design only. In the car, use three positions around the driver's head for routine design. Reserve near-field measurements for wiring checks and troubleshooting.
