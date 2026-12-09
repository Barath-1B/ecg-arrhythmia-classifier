# ECG hardware: AD8232 + Arduino UNO

Records a single-lead ECG and sends it over USB to the recorder or the web app.

```
electrodes -> AD8232 (amplify + filter) -> UNO (360 samples/s) -> USB -> recorder or web app
```

> **Status:** the firmware has not yet been verified on physical hardware.

## Safety: read this first

- **Run the laptop on battery, unplugged from the mains, whenever electrodes are attached.**
  Also disconnect anything else that is mains powered, such as a monitor, dock, printer or wired
  network. This circuit has no electrical isolation between the person and the computer.
- **Do not use it on anyone with a pacemaker, ICD or other implanted device.**
- Do not place electrodes on broken or irritated skin.
- This is **not a medical device**. It is for screening practice and education only.
- **Anyone with chest pain, fainting or breathlessness needs emergency care, whatever this shows.**

## Parts

- Arduino UNO (5 V, 16 MHz) and USB cable
- AD8232 ECG breakout board with its 3-lead electrode cable
- 3 disposable ECG electrodes (use fresh ones; dried gel is a common cause of noise)
- 5 jumper wires

## Wiring

| AD8232 | UNO | Purpose |
|---|---|---|
| GND | GND | Ground |
| 3.3V | **3.3V (not 5V)** | Power |
| OUTPUT | A0 | ECG signal |
| LO- | D11 | Electrode-off detection |
| LO+ | D10 | Electrode-off detection |
| SDN | not connected | Shutdown; pulling it low turns the chip off |

## Electrodes

| Lead | Position |
|---|---|
| RA | Right arm, or below the right collarbone |
| LA | Left arm, or below the left collarbone |
| RL | Right leg, or lower right abdomen (reference) |

Cable colours differ between kits, so go by the labels on your cable or board. Clean and dry the
skin first, then sit still with your arms relaxed, because muscle activity shows up as noise.

The model was trained on lead MLII. This placement does not reproduce that lead exactly.

## Flash the firmware

1. Open `ecg_uno/ecg_uno.ino` in the Arduino IDE.
2. Choose **Tools > Board > Arduino UNO** and the right port.
3. Click **Upload**.
4. Open Serial Monitor at **115200 baud**. You should see `# ecg-uno fs=360 adc_max=1023`, then
   numbers, or `!` while an electrode is off.
5. **Close Serial Monitor.** Only one program can use the port at a time.

## Record

**In the browser (Chrome or Edge on a computer):** start the backend and frontend, then open
**Live Recording**.

**On the command line:**

```bash
python src/ecg_recorder.py --list
python src/ecg_recorder.py --port COM3 --seconds 30 --out rec.csv
python src/ecg_analyzer.py rec.csv --patient-id P001
```

Both discard the first 3 seconds while the signal settles. Both stop if an electrode comes off or
the UNO misses a sample, because joining the pieces would create heartbeat intervals that never happened.

## Calibrate

Readings are converted with `mV = adc * vref_mv / 1023 / gain`, and then the median is removed.

- **Vref** (default 5000): the UNO's real supply voltage, which varies with the USB port. Measure
  between the 5V and GND pins with a multimeter, **with no electrodes attached**, and enter it in
  millivolts.
- **Gain** (default 1100): Analog Devices' evaluation board totals 1100 (100 x 11), but some
  breakout boards are described as 100. An R peak is usually about 0.5 to 2 mV. If yours is about
  11 times too large or too small, the gain setting is wrong.
- **Range:** at a gain of 1100 the board can only show about +/-1.5 mV, so a tall but healthy R peak
  can be cut off. Changing the gain setting does not help, because the board itself is the limit.
  Try a different electrode position.

## Troubleshooting

| Problem | Try |
|---|---|
| No boot line | Check the port, the 115200 baud setting, and that the sketch was uploaded |
| Port is busy | Close Serial Monitor, Serial Plotter and other browser tabs using it |
| Always `!` | Press the electrodes down, check the cable is fully inserted, check D10 and D11 |
| Thick, fuzzy trace | Mains hum: run on battery and move away from chargers and power cables |
| Slow drift | Breathing or movement: sit still and use fresh electrodes |
| Flat at the top or bottom, or a clipping warning | Reseat the electrodes and keep still. If it continues, the R peak may be too tall for the board: move the electrodes |
| Upside-down trace | RA and LA are swapped |

## Limitations

- **ST-elevation and "Possible MI" results are unreliable in both directions.** The filtering
  typical of these boards removes slow signals below about 0.5 Hz, which distorts the ST segment.
  A warning may be false, and **no warning does not rule out a heart attack.**
- **AFib may be missed.** The model is trained on MIT-BIH signals passed through a software model of
  this board's filter. In that simulation it finds about 69% of 30-second AFib windows (see
  `outputs/reports/ecg_ad8232_eval.json`), but this has not been measured on real recordings from the
  device. A "Normal" result from this device does not rule out AFib.
- One lead only, with 10-bit readings (about 4.4 uV per step at the default settings).
- Data lost on the USB link itself is not always detected, because samples are not numbered.
- The classifier was trained on MIT-BIH recordings and simulated copies of them, not on recordings
  from this device.

## Serial format

115200 baud, one line per sample, 360 samples per second.

| Line | Meaning |
|---|---|
| `# ecg-uno fs=360 adc_max=1023` | Sent once at boot. Opening the port normally resets the UNO. |
| `0` to `1023` | Raw ADC reading |
| `!` | An electrode is off |
| `# overrun` | At least one sample was missed |

## References

- [SparkFun AD8232 hookup guide](https://learn.sparkfun.com/tutorials/ad8232-heart-rate-monitor-hookup-guide)
- [Analog Devices AD8232 evaluation board guide (UG-514)](https://www.analog.com/media/en/technical-documentation/user-guides/AD8232-EVALZ_UG-514.pdf)
