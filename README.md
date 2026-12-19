# ASCEND_code

Code for **"Energy-Aware Joint Link and Security Adaptation with Ascon Lightweight Cryptography and Current-Trace
Anomaly Detection against Battery-Depletion Attacks in Medical IoT"** (ASCEND).

All results come from an event-level emulator of nRF52840/BLE and STM32WLE5/LoRa nodes calibrated on vendor datasheet
currents and on Ascon cycle counts from the NIST LWC microcontroller benchmark (measured on an nRF52840). No hardware
prototype or power analyser was used. Constants that the datasheets do not give are marked `ASSUMPTION` in
`platforms.py` and `emulator.py`.

## Files (flat layout)

| File | Purpose |
|---|---|
| `platforms.py` | Datasheet currents, BLE airtime, LoRa time on air, Ascon/AES cycle model (fit to the NIST benchmark) |
| `nist_lwc_nano33ble_ascon_aesgcm.csv` | Subset of the NIST LWC benchmark (nRF52840 board) used for the cycle fit |
| `scenario.py` | Benign traffic, channel, drifts and scripted attack campaigns (denial of sleep, replay flood, jamming) |
| `emulator.py` | Per-step event layout, energy, shunt + RC + ADC trace, application counters and software estimate |
| `detector.py` | Features, temporal convolutional autoencoder, conformal alarm, counter threshold IDS, attribution |
| `controller.py` | Security levels, requirement rule, ASCEND constrained controller, fixed baselines |
| `sim.py` | Closed-loop simulation, exploration policy for benign training data, screen-then-confirm detector |
| `run_experiments.py` | Trains detectors and runs all policies (attacked run + attack-free twin) for one node and seed |
| `aggregate.py` | Means, 95% t-intervals, Wilcoxon/Holm tests, open-loop detector scores -> `results_summary.json` |
| `figures.py`, `fig_system.py` | Figures of the paper (grayscale) |
| `results_summary.json` | Aggregated results used in the manuscript (`figures.py` reads it when `out/` is absent) |
| `fig*.png` | The figures of the paper as produced by the two figure scripts |

## Requirements

Python 3.10+, numpy, scipy, scikit-learn, matplotlib, torch (CPU).

## Reproduce

```bash
mkdir -p out figures
for s in 0 1 2 3 4; do
  python run_experiments.py nrf52840 $s
  python run_experiments.py stm32wl $s
done
python aggregate.py          # writes out/results_summary.json
python fig_system.py
python figures.py
```

Running the scripts creates `out/` (per-seed pickles, summary) and `figures/` next to them. One BLE seed takes about 10 min and one LoRa seed about 2 min on one CPU core. Seeds fix every random draw.

## Licence and citation

Released with release v.0.0.1 (research2441-tech/ASCEND_code: v.0.0.1). Please cite the paper when using this code.
