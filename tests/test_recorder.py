"""Serial recorder: shared contract, host state machine and CLI (no hardware, fake clock)."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import ecg_recorder
from ecg_analyzer import check_signal_quality, load_ecg_csv
from ecg_recorder import RecorderError, classify_line, clip_limits, main, record, to_mv

CONTRACT = json.loads(
    (Path(__file__).parent / "fixtures" / "ecg_serial_contract.json").read_text(encoding="utf-8"))

BOOT = b"# ecg-uno fs=360 adc_max=1023\r\n"
SETTLE = [b"338\r\n"] * 1080
SECONDS = 10
ADC = [300 + i % 200 for i in range(SECONDS * 360)]
SAMPLES = [b"%d\r\n" % a for a in ADC]
SILENCE = [None] * 8    # 8 read timeouts of 0.25 s = 2 s

PROBLEMS = [
    ([b"!\n"], "electrode"),
    ([b"# overrun\n"], "overrun"),
    ([b"51x\n"], "corrupt"),
    ([b"\n"], "corrupt"),
    ([b"\xff\xfe\n"], "corrupt"),
    ([BOOT], "restarted"),
    (SILENCE, "no data"),
]
PROBLEM_IDS = ["leadoff", "overrun", "corrupt", "empty-line", "non-ascii", "second-boot", "silence"]


class FakeTime:
    """A clock that only moves when a line (1/rate s) or a read timeout (0.25 s) is consumed."""

    def __init__(self, items, rate=360):
        self.now = 100.0
        self.items = items
        self.rate = rate

    def perf_counter(self):
        return self.now

    def __iter__(self):
        for item in self.items:
            self.now += 1 / self.rate if item else 0.25
            yield item


def run(items, rate=360):
    feed = FakeTime(items, rate)
    return record(feed, SECONDS, feed.perf_counter)


# ---- shared contract ----------------------------------------------------

@pytest.mark.parametrize("case", CONTRACT["lines"], ids=lambda c: repr(c["line"]))
def test_contract_lines(case):
    assert classify_line(case["line"]) == (case["type"], case.get("value"))


@pytest.mark.parametrize("case", CONTRACT["conversion"])
def test_contract_conversion(case):
    assert to_mv(case["adc"], case["vref_mv"], case["gain"]) == pytest.approx(case["mv"], abs=1e-6)


@pytest.mark.parametrize("case", CONTRACT["clip_limits"])
def test_contract_clip_limits(case):
    assert clip_limits(case["vref_mv"]) == (case["low"], case["high"])


@pytest.mark.parametrize("line", ["0512", " 512", "+5", "# hello"])
def test_lines_the_firmware_never_sends_are_corrupt(line):
    assert classify_line(line) == ("corrupt", None)


# ---- state machine ------------------------------------------------------

def test_records_exactly_the_samples_after_settling():
    adc, rate = run([BOOT, *SETTLE, *SAMPLES, b"999\n"])
    assert adc == ADC
    assert rate == pytest.approx(360)


def test_everything_before_boot_is_ignored():
    # Includes half a line left over from before the reset, glued to the boot line.
    noise = [b"512\n", b"!\n", b"# overrun\n", b"\xff\x00\n", b"\n", None, b"51", None]
    adc, _ = run([*noise, BOOT, *SETTLE, *SAMPLES])
    assert adc == ADC


@pytest.mark.parametrize("items", [
    [None] * 30,
    [b"512\n"] * 2000,
    [b"\xf0"] * 2000,                                 # wrong baud: bytes but never a newline
    [b"# ecg-uno fs=250 adc_max=1023\n"] + [None] * 30,
], ids=["silent", "samples-only", "no-newline", "other-rate-sketch"])
def test_no_boot_line(items):
    with pytest.raises(RecorderError, match="(?i)wrong port.*sketch"):
        run(items)


@pytest.mark.parametrize("problem, message", PROBLEMS, ids=PROBLEM_IDS)
def test_problem_while_recording_aborts(problem, message):
    with pytest.raises(RecorderError, match=f"(?i){message}"):
        run([BOOT, *SETTLE, *SAMPLES[:500], *problem, *SAMPLES])


@pytest.mark.parametrize("problem, _message", PROBLEMS, ids=PROBLEM_IDS)
def test_problem_while_settling_restarts_the_count(problem, _message):
    # 1079 good samples, a problem, then a full 1080 must be discarded again.
    adc, _ = run([BOOT, *SETTLE[1:], *problem, *SETTLE, *SAMPLES])
    assert adc == ADC


def test_short_pause_is_not_silence():
    adc, _ = run([BOOT, *SETTLE[:500], *SILENCE[1:], *SETTLE[500:], *SAMPLES])
    assert adc == ADC


def test_host_stall_is_silence_even_if_a_line_is_waiting():
    feed = FakeTime([BOOT, *SETTLE, *SAMPLES])

    def stalled():
        for i, item in enumerate(feed):
            if i == 2000:
                feed.now += 2
            yield item

    with pytest.raises(RecorderError, match="(?i)no data"):
        record(stalled(), SECONDS, feed.perf_counter)


@pytest.mark.parametrize("item, message", [
    (b"!\n", "electrode"), (None, "no data")])
def test_settling_timeout_names_the_cause(item, message):
    with pytest.raises(RecorderError, match=f"(?i)30 s.*{message}"):
        run([BOOT] + [item] * 360 * 31)


def test_settling_timeout_when_samples_are_too_slow():
    with pytest.raises(RecorderError, match="(?i)30 s.*slow"):
        run([BOOT, *SETTLE], rate=30)


def test_partial_line_is_joined_not_misread():
    i = 1000
    assert SAMPLES[i] == b"300\r\n"
    split = [*SAMPLES[:i], b"30", b"", b"0\r", None, b"\n", *SAMPLES[i + 1:]]
    # The short pauses also slow the stream, so feed the rest slightly fast.
    adc, _ = run([BOOT, *SETTLE, *split], rate=375)
    assert adc == ADC


def test_unfinished_line_is_never_counted():
    with pytest.raises(RecorderError):
        run([BOOT, *SETTLE, *SAMPLES[:-1], b"51", *SILENCE])


@pytest.mark.parametrize("rate", [350, 370])
def test_wrong_rate_rejected(rate):
    with pytest.raises(RecorderError, match=f"{rate}.*360"):
        run([BOOT, *SETTLE, *SAMPLES], rate=rate)


@pytest.mark.parametrize("rate", [354, 366])
def test_rate_within_two_percent_accepted(rate):
    assert run([BOOT, *SETTLE, *SAMPLES], rate=rate)[1] == pytest.approx(rate)


# ---- CLI ----------------------------------------------------------------

class FakePort:
    def __init__(self, items, error, rate):
        self.feed = FakeTime(items, rate)
        self.reader = iter(self.feed)
        self.error = error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def read_until(self, _end):
        for item in self.reader:
            return item or b""
        raise self.error


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """Run main() against a fake port; returns (exit code, output path)."""
    out = tmp_path / "rec.csv"

    def _run(items, *extra, error=None, rate=360):
        port = FakePort(items, error or OSError("ClearCommError failed"), rate)
        monkeypatch.setattr(ecg_recorder, "open_port", lambda name: port)
        monkeypatch.setattr(ecg_recorder, "time", port.feed)
        return main(["--port", "COM3", "--seconds", str(SECONDS), "--out", str(out), *extra]), out

    return _run


def test_round_trip_through_analyzer_loader(cli, capsys):
    code, out = cli([BOOT, *SETTLE, *SAMPLES], "--gain", "100", "--vref-mv", "4812.5")
    assert code == 0
    raw = out.read_bytes()
    assert raw.startswith(b"# ecg-uno recording\n# fs=360 vref_mv=4812.5 gain=100\n"
                          b"# units=mV median-removed\n")
    assert b"\r" not in raw and raw.endswith(b"\n")
    signal = load_ecg_csv(str(out))
    assert signal == pytest.approx(to_mv(ADC, 4812.5, 100), abs=1e-6)
    assert check_signal_quality(signal, 360) is None

    text = capsys.readouterr().out
    assert "10.0 s" in text and "360.0 Hz" in text
    assert "python src/ecg_analyzer.py" in text and "not diagnosis" in text
    assert "WARNING" not in text


@pytest.mark.parametrize("clipped, warns", [(36, False), (37, True)])
def test_clipping_warns_above_one_percent(cli, capsys, clipped, warns):
    code, out = cli([BOOT, *SETTLE, *[b"670\n"] * clipped, *SAMPLES[clipped:]])
    assert code == 0 and out.exists()
    assert ("WARNING" in capsys.readouterr().out) is warns


@pytest.mark.parametrize("items, kwargs, code, message", [
    ([None] * 30, {}, 1, "wrong port"),
    ([BOOT, *SETTLE, *SAMPLES[:99], b"!\n"], {}, 1, "electrode"),
    ([BOOT, *SETTLE, *SAMPLES[:99]], {}, 1, "unplugged"),
    ([BOOT, *SETTLE, *SAMPLES], {"rate": 300}, 1, "300.0 hz"),
    ([BOOT, *SETTLE, *SAMPLES[:99]], {"error": KeyboardInterrupt()}, 130, "stopped"),
], ids=["no-boot", "leadoff", "unplugged", "wrong-rate", "ctrl-c"])
def test_failure_leaves_no_file(cli, capsys, items, kwargs, code, message):
    got, out = cli(items, **kwargs)
    assert got == code
    assert message in capsys.readouterr().err.lower()
    assert list(out.parent.iterdir()) == []


def test_existing_file_needs_force(cli, tmp_path, capsys):
    out = tmp_path / "rec.csv"
    out.write_text("precious")
    good = [BOOT, *SETTLE, *SAMPLES]
    assert cli(good)[0] == 1
    assert "--force" in capsys.readouterr().err
    assert cli(good[:2000], "--force")[0] == 1      # a failed recording keeps the old file
    assert out.read_text() == "precious"
    assert cli(good, "--force")[0] == 0
    assert len(load_ecg_csv(str(out))) == len(ADC)


def test_unwritable_output_fails_before_recording(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ecg_recorder, "open_port", lambda name: pytest.fail("port was opened"))
    assert main(["--port", "COM3", "--out", str(tmp_path / "missing" / "rec.csv")]) == 1
    assert "cannot write" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("extra", [
    ["--seconds", "9"], ["--seconds", "601"], ["--gain", "0"], ["--gain", "nan"],
    ["--vref-mv", "inf"], ["--vref-mv", "-5000"],
])
def test_bad_arguments(extra, tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--port", "COM3", "--out", str(tmp_path / "rec.csv"), *extra])
    assert exc.value.code == 2


@pytest.mark.parametrize("error, message", [
    (OSError("could not open port 'COM3': FileNotFoundError(2, 'x', None, 2)"), "not found"),
    (OSError("could not open port 'COM3': PermissionError(13, 'x', None, 5)"), "in use"),
    (OSError(2, "could not open port /dev/ttyACM0"), "not found"),
    (OSError(16, "could not open port /dev/ttyACM0"), "in use"),
    (OSError("something else"), "something else"),
])
def test_open_errors(monkeypatch, error, message):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(Serial=fail))
    with pytest.raises(RecorderError, match=message):
        ecg_recorder.open_port("COM3")


def test_import_is_light():
    code = ("import sys, ecg_recorder; "
            "sys.exit(bool({'serial', 'ecg_phase1', 'matplotlib', 'wfdb'} & set(sys.modules)))")
    src = Path(ecg_recorder.__file__).parent
    assert subprocess.run([sys.executable, "-c", code], cwd=src).returncode == 0
