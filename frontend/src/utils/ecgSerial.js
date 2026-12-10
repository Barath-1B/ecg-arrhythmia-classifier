// Serial protocol and recording state machine for the Arduino UNO + AD8232.
// No DOM and no clock: callers pass lines and millisecond timestamps in.
// The Python recorder follows the same rules; both are tested against
// tests/fixtures/ecg_serial_contract.json.

export const FS = 360
export const ADC_MAX = 1023
export const DEFAULT_VREF_MV = 5000
export const DEFAULT_GAIN = 1100
export const DEFAULT_SECONDS = 30
export const MIN_SECONDS = 10
export const MAX_SECONDS = 600
export const SETTLE_SAMPLES = 3 * FS
export const BOOT_TIMEOUT_MS = 5000
export const SILENCE_MS = 2000
export const RATE_TOLERANCE = 0.02
export const CLIP_WARN_FRACTION = 0.01

const stripCr = line => line.replace(/\r$/, '')
const BOOT_LINE = `# ecg-uno fs=${FS} adc_max=${ADC_MAX}`
const AD8232_SUPPLY_MV = 3300
const CLIP_MARGIN = 5

// ── Lines ────────────────────────────────────────────────────

// Returns a function that takes text chunks, split anywhere, and returns the
// lines completed so far. An unfinished line is held until its newline arrives.
export function createLineSplitter() {
  let rest = ''
  return (chunk) => {
    const lines = (rest + chunk).split('\n')
    rest = lines.pop()
    return lines
  }
}

export function classifyLine(line) {
  const text = stripCr(line)
  if (text === BOOT_LINE) return { type: 'boot' }
  if (text === '# overrun') return { type: 'overrun' }
  if (text === '!') return { type: 'leadoff' }
  // The firmware never sends leading zeros; "0512" is two samples run together.
  if (/^(0|[1-9][0-9]{0,3})$/.test(text) && Number(text) <= ADC_MAX) {
    return { type: 'sample', value: Number(text) }
  }
  return { type: 'corrupt' }
}

// ── Conversion ───────────────────────────────────────────────

function median(values) {
  const sorted = Float64Array.from(values).sort()
  const mid = sorted.length >> 1
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

export function toMillivolts(adc, vrefMv, gain) {
  const mv = adc.map(a => a * vrefMv / ADC_MAX / gain)
  const mid = median(mv)
  return mv.map(v => v - mid)
}

// The AD8232 runs at 3.3 V, so with a 5 V reference its top rail is below 1023.
export function clipLimits(vrefMv) {
  const rail = Math.min(ADC_MAX, Math.floor(AD8232_SUPPLY_MV / vrefMv * ADC_MAX))
  return { low: CLIP_MARGIN, high: rail - CLIP_MARGIN }
}

export function clippedFraction(adc, vrefMv) {
  const { low, high } = clipLimits(vrefMv)
  return adc.filter(a => a <= low || a >= high).length / adc.length
}

export function buildCsv(adc, vrefMv, gain) {
  return [
    '# ecg-uno recording',
    `# fs=${FS} vref_mv=${vrefMv} gain=${gain}`,
    '# units=mV median-removed',
    ...toMillivolts(adc, vrefMv, gain).map(v => v.toFixed(6)),
  ].join('\n') + '\n'
}

// Returns an error message, or '' if the settings are usable.
export function validateSettings({ seconds, gain, vrefMv }) {
  if (!Number.isInteger(seconds) || seconds < MIN_SECONDS || seconds > MAX_SECONDS) {
    return `Duration must be a whole number of seconds from ${MIN_SECONDS} to ${MAX_SECONDS}.`
  }
  if (!Number.isFinite(gain) || gain <= 0) return 'Gain must be a number greater than 0.'
  if (!Number.isFinite(vrefMv) || vrefMv <= 0) {
    return 'Reference voltage must be a number of millivolts greater than 0.'
  }
  return ''
}

// ── Recording state machine ──────────────────────────────────

const ABORT_MESSAGES = {
  no_boot: 'The board did not identify itself within 5 seconds. Check that this is the right port and that the ecg_uno sketch is uploaded.',
  leadoff: 'An electrode came off during the recording. Reattach it and record again.',
  overrun: 'The board missed a sample, so the timing is no longer reliable. Record again.',
  corrupt: 'Garbled data arrived during the recording. Check the USB cable, then record again.',
  reset: 'The board restarted during the recording. Check the USB cable, then record again.',
  silence: 'No data arrived for 2 seconds. Check the USB cable, keep this tab visible, then record again.',
}

// phase: wait_boot -> settling -> recording -> done, or aborted with
// `reason` and `message` set. A gap is never spliced over, because that would
// fabricate RR intervals.
export class Recorder {
  phase = 'wait_boot'
  electrodes = 'unknown' // unknown | on | off
  settled = 0            // consecutive good samples while settling
  samples = []           // raw ADC values
  rate = null            // measured Hz, once all samples are in
  reason = null
  message = ''

  constructor(seconds, now) {
    this.target = seconds * FS
    this.startedAt = now
    this.lastLineAt = now
    this.firstSampleAt = null
  }

  get finished() {
    return this.phase === 'done' || this.phase === 'aborted'
  }

  // Call regularly: when the board goes quiet, no line arrives to notice it.
  tick(now) {
    if (this.phase === 'wait_boot' && now - this.startedAt >= BOOT_TIMEOUT_MS) {
      this.#abort('no_boot')
    } else if (now - this.lastLineAt >= SILENCE_MS) {
      if (this.phase === 'recording') this.#abort('silence')
      if (this.phase === 'settling') {
        this.settled = 0
        this.electrodes = 'unknown'
      }
    }
  }

  // Returns the classified line, or null if the line was ignored.
  feed(line, now) {
    // Browsers throttle timers in hidden tabs, so also check for a gap here.
    this.tick(now)
    if (this.finished) return null
    this.lastLineAt = now

    if (this.phase === 'wait_boot') {
      // endsWith: the reset can cut off an old line, leaving "51# ecg-uno ...".
      if (!stripCr(line).endsWith(BOOT_LINE)) return null
      this.phase = 'settling'
      return { type: 'boot' }
    }

    const parsed = classifyLine(line)
    const { type } = parsed

    if (type === 'sample') this.electrodes = 'on'
    if (type === 'leadoff') this.electrodes = 'off'

    if (this.phase === 'settling') {
      this.settled = type === 'sample' ? this.settled + 1 : 0
      if (this.settled === SETTLE_SAMPLES) this.phase = 'recording'
    } else if (type === 'sample') {
      this.#record(parsed.value, now)
    } else {
      this.#abort(type === 'boot' ? 'reset' : type)
    }
    return parsed
  }

  #record(value, now) {
    if (this.samples.length === 0) this.firstSampleAt = now
    this.samples.push(value)
    if (this.samples.length < this.target) return

    this.rate = (this.samples.length - 1) / ((now - this.firstSampleAt) / 1000)
    if (Math.abs(this.rate - FS) > FS * RATE_TOLERANCE) {
      this.#abort('rate', `The measured sampling rate was ${this.rate.toFixed(1)} Hz instead of ${FS} Hz, so heart rate and rhythm would be wrong. Keep this tab visible and record again.`)
    } else {
      this.phase = 'done'
    }
  }

  #abort(reason, message = ABORT_MESSAGES[reason]) {
    this.phase = 'aborted'
    this.reason = reason
    this.message = message
  }
}
