# -*- coding: utf-8 -*-
"""
ECG Monitor - Serial Recorder (Arduino UNO + AD8232)
====================================================
Records a single-lead ECG over USB serial into a CSV that ecg_analyzer.py reads.

Usage
-----
    python src/ecg_recorder.py --list
    python src/ecg_recorder.py --port COM3 --seconds 30 --out rec.csv

A recording is always one unbroken run of samples. Any gap (electrode off, sample
missed by the UNO, corrupt line, restart, silence) aborts it, because joining the pieces would
invent RR intervals. Nothing is saved unless the whole recording succeeds.

The line format is shared with the browser recorder and pinned by
tests/fixtures/ecg_serial_contract.json.
"""

import argparse
import errno
import math
import os
import re
import statistics
import sys
import time

# Not imported from ecg_phase1, which pulls in matplotlib and wfdb.
FS        = 360
ADC_MAX   = 1023
BAUD      = 115200
BOOT_LINE = "# ecg-uno fs=360 adc_max=1023"

BOOT_TIMEOUT_S   = 5.0
SETTLE_SAMPLES   = 3 * FS
SETTLE_TIMEOUT_S = 30.0
SILENCE_S        = 2.0
RATE_TOLERANCE   = 0.02

AD8232_SUPPLY_MV = 3300   # the amplifier's top rail, below the UNO's 5 V reference
CLIP_MARGIN      = 5
CLIP_WARN        = 0.01

PROBLEMS = {
    "leadoff": "Electrode off. Check that all three pads are attached and the lead is plugged in.",
    "overrun": "Overrun: the Arduino missed a sample. Try recording again.",
    "corrupt": "Corrupt line received. Check the USB cable and try again.",
    "boot":    "The Arduino restarted. Check the USB cable and its power.",
    "silence": f"No data for {SILENCE_S:.0f} s. Was the Arduino unplugged?",
}


SAFETY = """\
SAFETY: run the laptop on battery, unplugged from the mains, while electrodes are attached.
        Do not use on anyone with a pacemaker or ICD.
"""
LIMITS = """\
For screening and education only, not diagnosis. On this device:
  - AFib is likely to be missed (based on simulation). "Normal" does not rule it out.
  - ST and "Possible MI" results are unreliable. No warning does not rule out a heart attack.
    For chest pain or other symptoms, get emergency help."""


class RecorderError(Exception):
    """A recording failure with a message meant for the user."""


def classify_line(line: str) -> tuple[str, int | None]:
    """Return (type, value) for one received line without its newline."""
    line = line.removesuffix("\r")
    if line == BOOT_LINE:
        return "boot", None
    if line == "# overrun":
        return "overrun", None
    if line == "!":
        return "leadoff", None
    # No leading zeros: "0512" is "0" and "512" with a lost newline, not a sample.
    if re.fullmatch(r"0|[1-9][0-9]{0,3}", line) and int(line) <= ADC_MAX:
        return "sample", int(line)
    return "corrupt", None


def to_mv(adc: list[int], vref_mv: float, gain: float) -> list[float]:
    """Convert raw ADC samples to electrode millivolts with the median removed."""
    mv = [a * vref_mv / ADC_MAX / gain for a in adc]
    median = statistics.median(mv)
    return [v - median for v in mv]


def clip_limits(vref_mv: float) -> tuple[int, int]:
    """Return (low, high); a sample is clipped if adc <= low or adc >= high."""
    top = math.floor(min(ADC_MAX, AD8232_SUPPLY_MV / vref_mv * ADC_MAX))
    return CLIP_MARGIN, top - CLIP_MARGIN


def record(chunks, seconds: int, clock) -> tuple[list[int], float]:
    """
    Wait for boot, let the signal settle, then collect seconds * FS samples.

    Parameters
    ----------
    chunks  : iterable of bytes, each at most one line. A read timeout gives b"" or
              None, or the unfinished start of a line. Only a newline completes a
              line, so "51" is held until the rest of "512\\n" arrives, and an empty
              (corrupt) line is b"\\n", never b"".
    seconds : recording length
    clock   : function returning monotonic seconds

    Returns
    -------
    (adc samples, measured rate in Hz). Raises RecorderError on any failure.
    """
    state   = "wait_boot"
    started = last_line = clock()
    buffer  = b""
    settled = 0
    problem = None
    adc     = []

    for chunk in chunks:
        now = clock()
        buffer += chunk or b""
        line = None
        if buffer.endswith(b"\n"):
            line, buffer = buffer[:-1].decode("ascii", "replace"), b""

        if state == "wait_boot":
            if now - started >= BOOT_TIMEOUT_S:
                raise RecorderError(
                    f"No start-up message from the Arduino within {BOOT_TIMEOUT_S:.0f} s. "
                    "Wrong port, or the ECG sketch is not flashed (or is another version). "
                    "Use --list to see the ports.")
            # endswith: the reset can cut off an old line, leaving "51# ecg-uno ...".
            if line is not None and line.removesuffix("\r").endswith(BOOT_LINE):
                state = "settling"
                started = last_line = now
                print("Arduino found. Letting the signal settle, keep still ...")
            continue

        if now - last_line >= SILENCE_S:
            kind = "silence"
        elif line is not None:
            kind, value = classify_line(line)
        else:
            kind = None   # read timeout or unfinished line
        if kind:
            last_line = now

        if state == "settling":
            if now - started >= SETTLE_TIMEOUT_S:
                raise RecorderError(
                    f"No steady signal within {SETTLE_TIMEOUT_S:.0f} s. "
                    + PROBLEMS.get(problem, "Samples are arriving too slowly."))
            if kind == "sample":
                settled += 1
                if settled == SETTLE_SAMPLES:
                    state = "recording"
                    print(f"Recording {seconds} s, keep still ...")
            elif kind:
                settled = 0
                if kind != problem:
                    print(f"  Waiting: {PROBLEMS[kind]}")
                problem = kind
            continue

        if kind == "sample":
            if not adc:
                first = now
            adc.append(value)
            if len(adc) == seconds * FS:
                break
        elif kind:
            raise RecorderError(f"Recording aborted after {len(adc) / FS:.1f} s. {PROBLEMS[kind]}")
    else:
        raise RecorderError("The data stream ended before the recording was complete.")

    elapsed = now - first
    rate = (len(adc) - 1) / elapsed if elapsed > 0 else math.inf
    if abs(rate - FS) > FS * RATE_TOLERANCE:
        raise RecorderError(
            f"Wrong sampling rate: measured {rate:.1f} Hz, expected {FS} Hz. "
            "Close other programs and try again, or re-flash the sketch.")
    return adc, rate


def open_port(port: str):
    """Open the serial port (this resets the UNO) or raise a readable RecorderError."""
    import serial
    try:
        # exclusive: on Linux/macOS a second reader would silently steal bytes.
        return serial.Serial(port, BAUD, timeout=0.25, exclusive=True)
    except OSError as e:   # SerialException; on Windows the cause is only in the text
        if e.errno == errno.ENOENT or "FileNotFoundError" in str(e):
            raise RecorderError(f"Port {port} not found. Use --list to see the ports.") from e
        if (e.errno in (errno.EACCES, errno.EBUSY, errno.EAGAIN)
                or "PermissionError" in str(e)):
            raise RecorderError(
                f"Port {port} is in use or not permitted. Close the Arduino Serial Monitor "
                "and any browser tab that is using it.") from e
        raise RecorderError(f"Could not open {port}: {e}") from e


def capture(port: str, seconds: int) -> tuple[list[int], float]:
    """Record from a real serial port."""
    with open_port(port) as ser:
        try:
            # read_until, not readline: readline never times out on a stream that
            # has no newlines (wrong baud rate).
            return record(iter(lambda: ser.read_until(b"\n"), None), seconds, time.perf_counter)
        except OSError as e:
            raise RecorderError(f"Lost the connection to {port}. Was it unplugged? ({e})") from e


def list_ports() -> None:
    from serial.tools.list_ports import comports
    ports = sorted(comports())
    for p in ports:
        print(f"{p.device}  {p.description}")
    if not ports:
        print("No serial ports found. Is the Arduino plugged in?")


def record_to_csv(args) -> None:
    """Record, write the CSV and print a summary. Leaves no file behind on failure."""
    if os.path.exists(args.out) and not args.force:
        raise RecorderError(f"{args.out} already exists. Use --force to overwrite it.")
    part = args.out + ".part"
    try:
        # Open the files first, so a bad path or a CSV locked by Excel fails now and
        # not after the recording.
        try:
            if os.path.exists(args.out):
                open(args.out, "r+b").close()
            f = open(part, "w", newline="\n")
        except OSError as e:
            raise RecorderError(f"Cannot write {args.out}: {e}") from e
        print(SAFETY)
        with f:
            adc, rate = capture(args.port, args.seconds)
            f.write("# ecg-uno recording\n"
                    f"# fs={FS} vref_mv={args.vref_mv:.15g} gain={args.gain:.15g}\n"
                    "# units=mV median-removed\n")
            f.writelines(f"{v:.6f}\n" for v in to_mv(adc, args.vref_mv, args.gain))
        os.replace(part, args.out)
    finally:
        if os.path.exists(part):
            os.remove(part)

    print(f"Saved {args.out}: {len(adc) / FS:.1f} s, measured rate {rate:.1f} Hz")
    low, high = clip_limits(args.vref_mv)
    clipped = sum(a <= low or a >= high for a in adc) / len(adc)
    if clipped > CLIP_WARN:
        print(f"WARNING: {clipped:.1%} of samples are clipped. "
              "Check the electrodes and keep still. If it keeps happening, the heartbeat may "
              "be too tall for this amplifier: try a different electrode position.")
    path = f'"{args.out}"' if " " in args.out else args.out
    print(f"Next: python src/ecg_analyzer.py {path}")
    print(LIMITS)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Record an ECG from an Arduino UNO + AD8232")
    parser.add_argument("--list",    action="store_true", help="List serial ports and exit")
    parser.add_argument("--port",    help="Serial port, e.g. COM3 or /dev/ttyACM0")
    parser.add_argument("--out",     help="Output CSV path")
    parser.add_argument("--seconds", type=int,   default=30,
                        help="Recording length, 10 to 600 (default: 30)")
    parser.add_argument("--gain",    type=float, default=1100,
                        help="AD8232 board gain (default: 1100)")
    parser.add_argument("--vref-mv", type=float, default=5000,
                        help="Arduino ADC reference in mV (default: 5000)")
    parser.add_argument("--force",   action="store_true", help="Overwrite an existing output file")
    args = parser.parse_args(argv)

    if not args.list:
        if not args.port or not args.out:
            parser.error("--port and --out are required (or use --list)")
        if not 10 <= args.seconds <= 600:
            parser.error("--seconds must be from 10 to 600")
        for name, value in (("--gain", args.gain), ("--vref-mv", args.vref_mv)):
            if not (math.isfinite(value) and value > 0):
                parser.error(f"{name} must be a finite number above 0")

    try:
        if args.list:
            list_ports()
        else:
            record_to_csv(args)
        return 0
    except KeyboardInterrupt:
        print("\nStopped. Nothing was saved.", file=sys.stderr)
        return 130
    except ImportError:
        print("ERROR: pyserial is not installed. Run: pip install pyserial", file=sys.stderr)
    except (RecorderError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
    return 1


# =============================================================================
if __name__ == "__main__":
    sys.exit(main())
