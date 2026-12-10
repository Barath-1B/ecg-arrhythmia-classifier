import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import {
  FS, SETTLE_SAMPLES, Recorder, buildCsv, classifyLine, clipLimits, clippedFraction,
  createLineSplitter, toMillivolts, validateSettings,
} from './ecgSerial.js'

const fixture = JSON.parse(readFileSync(
  new URL('../../../tests/fixtures/ecg_serial_contract.json', import.meta.url), 'utf8'))
const BOOT = '# ecg-uno fs=360 adc_max=1023'
const SECONDS = 10

// Drives a Recorder with a clock that advances one sample period per line.
function board(hz = FS) {
  const rec = new Recorder(SECONDS, 0)
  const b = {
    rec,
    now: 0,
    send(line, count = 1) {
      for (let i = 0; i < count; i++) {
        b.now += 1000 / hz
        rec.feed(line, b.now)
      }
    },
  }
  return b
}

function recordingBoard(hz) {
  const b = board(hz)
  b.send(BOOT)
  b.send('500', SETTLE_SAMPLES)
  assert.equal(b.rec.phase, 'recording')
  return b
}

// ── Shared fixture ───────────────────────────────────────────

for (const { line, ...expected } of fixture.lines) {
  test(`fixture line ${JSON.stringify(line)} is ${expected.type}`, () => {
    assert.deepEqual(classifyLine(line), expected)
  })
}

fixture.conversion.forEach(({ adc, vref_mv, gain, mv }, i) => {
  test(`fixture conversion ${i}`, () => {
    const actual = toMillivolts(adc, vref_mv, gain)
    assert.deepEqual(actual.map(v => Number(v.toFixed(6))), mv)
  })
})

for (const { vref_mv, low, high } of fixture.clip_limits) {
  test(`fixture clip limits at ${vref_mv} mV`, () => {
    assert.deepEqual(clipLimits(vref_mv), { low, high })
  })
}

// ── Lines, CSV, clipping, settings ───────────────────────────

test('two samples run together by a lost newline are corrupt', () => {
  for (const line of ['0512', '00', '0512\r', '512513']) {
    assert.deepEqual(classifyLine(line), { type: 'corrupt' })
  }
})

test('lines survive every possible chunk split', () => {
  const text = `12\r\n${BOOT}\r\n512\r\n!\r\n7`
  const expected = ['12\r', `${BOOT}\r`, '512\r', '!\r']
  for (let i = 0; i <= text.length; i++) {
    const split = createLineSplitter()
    assert.deepEqual([...split(text.slice(0, i)), ...split(text.slice(i))], expected)
  }
  const split = createLineSplitter()
  assert.deepEqual([...text].flatMap(split), expected)
  assert.deepEqual(split('8\n'), ['78'])
})

test('CSV has the contract header and six decimals', () => {
  assert.equal(buildCsv([300, 338, 340, 500], 5000, 1100), [
    '# ecg-uno recording',
    '# fs=360 vref_mv=5000 gain=1100',
    '# units=mV median-removed',
    '-0.173287', '-0.004443', '0.004443', '0.715365', '',
  ].join('\n'))
})

test('CSV header numbers have no trailing .0', () => {
  const header = (vref, gain) => buildCsv([1, 2], Number(vref), Number(gain)).split('\n')[1]
  assert.equal(header('5000.0', '1100.0'), '# fs=360 vref_mv=5000 gain=1100')
  assert.equal(header('4880.5', '100'), '# fs=360 vref_mv=4880.5 gain=100')
})

test('samples on or beyond either clip limit count as clipped', () => {
  assert.equal(clippedFraction([5, 6, 669, 670], 5000), 0.5)
  assert.equal(clippedFraction([0, 1023, 300, 400], 5000), 0.5)
})

test('settings are validated', () => {
  const ok = { seconds: 30, gain: 1100, vrefMv: 5000 }
  assert.equal(validateSettings(ok), '')
  for (const seconds of [10, 600]) assert.equal(validateSettings({ ...ok, seconds }), '')
  for (const seconds of [9, 601, 10.5, NaN]) assert.match(validateSettings({ ...ok, seconds }), /Duration/)
  for (const bad of [0, -1, NaN, Infinity]) {
    assert.match(validateSettings({ ...ok, gain: bad }), /Gain/)
    assert.match(validateSettings({ ...ok, vrefMv: bad }), /Reference/)
  }
})

// ── State machine ────────────────────────────────────────────

test('a clean recording discards the settling samples and completes', () => {
  const b = recordingBoard()
  assert.equal(b.rec.samples.length, 0)
  b.send('400', SECONDS * FS - 1)
  assert.equal(b.rec.phase, 'recording')
  b.send('401')
  assert.equal(b.rec.phase, 'done')
  assert.equal(b.rec.samples.length, SECONDS * FS)
  assert.equal(b.rec.samples[0], 400)
  assert.equal(b.rec.samples.at(-1), 401)
  assert.ok(Math.abs(b.rec.rate - FS) < 0.01)
  b.send('!')
  b.rec.tick(b.now + 60000)
  assert.equal(b.rec.phase, 'done')
})

test('everything before the boot line is ignored', () => {
  const b = board()
  for (const line of ['512', '!', '# overrun', 'junk', '', '# ecg-uno fs=250 adc_max=1023']) b.send(line)
  assert.equal(b.rec.phase, 'wait_boot')
  assert.equal(b.rec.electrodes, 'unknown')
  b.send(BOOT)
  assert.equal(b.rec.phase, 'settling')
})

test('a boot line glued to a cut-off line counts only while waiting for boot', () => {
  const b = board()
  b.send(`51${BOOT}\r`)
  assert.equal(b.rec.phase, 'settling')
  b.send('500', 10)
  b.send(`51${BOOT}`)
  assert.equal(b.rec.settled, 0)
  b.send('500', SETTLE_SAMPLES)
  b.send(`51${BOOT}`)
  assert.equal(b.rec.reason, 'corrupt')
})

test('a boot line with another sampling rate ends in the boot timeout', () => {
  const b = board()
  b.send('# ecg-uno fs=250 adc_max=1023')
  b.rec.tick(5000)
  assert.equal(b.rec.reason, 'no_boot')
})

test('no boot line within 5 s aborts, even while other data arrives', () => {
  const silent = new Recorder(SECONDS, 1000)
  silent.tick(5999)
  assert.equal(silent.phase, 'wait_boot')
  silent.tick(6000)
  assert.equal(silent.reason, 'no_boot')

  const chatty = board()
  chatty.send('512', 5 * FS + 1)
  assert.equal(chatty.rec.reason, 'no_boot')
})

for (const line of ['!', '# overrun', 'junk', BOOT]) {
  test(`${JSON.stringify(line)} restarts settling`, () => {
    const b = board()
    b.send(BOOT)
    b.send('500', SETTLE_SAMPLES - 1)
    b.send(line)
    assert.equal(b.rec.settled, 0)
    b.send('500', SETTLE_SAMPLES - 1)
    assert.equal(b.rec.phase, 'settling')
    b.send('500')
    assert.equal(b.rec.phase, 'recording')
  })
}

test('silence restarts settling without aborting, from the timer or a late line', () => {
  const b = board()
  b.send(BOOT)
  b.send('500', 100)
  b.rec.tick(b.now + 2000)
  assert.equal(b.rec.phase, 'settling')
  assert.equal(b.rec.settled, 0)
  assert.equal(b.rec.electrodes, 'unknown')

  b.send('500', SETTLE_SAMPLES - 1)
  b.now += 2000
  b.send('500', SETTLE_SAMPLES - 1)
  assert.equal(b.rec.phase, 'settling')
})

for (const [line, reason] of [
  ['!', 'leadoff'], ['# overrun', 'overrun'], ['51x', 'corrupt'], [BOOT, 'reset'],
]) {
  test(`${JSON.stringify(line)} aborts a recording as ${reason}`, () => {
    const b = recordingBoard()
    b.send('500', 10)
    b.send(line)
    assert.equal(b.rec.phase, 'aborted')
    assert.equal(b.rec.reason, reason)
    assert.ok(b.rec.message)
    b.send('500', 10)
    assert.equal(b.rec.samples.length, 10)
  })
}

test('2 s of silence aborts a recording from the timer', () => {
  const b = recordingBoard()
  b.rec.tick(b.now + 1999)
  assert.equal(b.rec.phase, 'recording')
  b.rec.tick(b.now + 2000)
  assert.equal(b.rec.reason, 'silence')
})

test('a 2 s gap aborts even if data resumes before the timer fires', () => {
  const b = recordingBoard()
  b.send('500', 10)
  b.rec.feed('500', b.now + 2500)
  assert.equal(b.rec.reason, 'silence')
  assert.equal(b.rec.samples.length, 10)
})

test('a hidden tab that delays reads keeps every sample or aborts', () => {
  // Lines delivered in batches, as when the page only wakes every batchMs.
  const deliver = (batchMs) => {
    const b = recordingBoard()
    for (let i = 0; i < SECONDS * FS; i++) {
      const sentAt = b.now + i * 1000 / FS
      b.rec.feed(String(i % 1000), Math.ceil(sentAt / batchMs) * batchMs)
    }
    return b.rec
  }
  const ok = deliver(100)
  assert.equal(ok.phase, 'done')
  assert.ok(ok.samples.every((v, i) => v === i % 1000))
  assert.equal(deliver(2500).reason, 'silence')
})

test('a measured rate exactly 2% off is accepted', () => {
  for (const hz of [FS * 0.98, FS * 1.02]) {
    const b = recordingBoard()
    const n = SECONDS * FS
    for (let i = 0; i < n; i++) b.rec.feed('500', b.now + i * 1000 / hz)
    assert.equal(b.rec.phase, 'done', `${hz} Hz measured as ${b.rec.rate}`)
  }
})

test('a measured rate more than 2% off is rejected', () => {
  for (const [hz, phase] of [[352, 'aborted'], [354, 'done'], [366, 'done'], [368, 'aborted']]) {
    const b = recordingBoard(hz)
    b.send('500', SECONDS * FS)
    assert.equal(b.rec.phase, phase, `${hz} Hz`)
    assert.equal(b.rec.reason, phase === 'aborted' ? 'rate' : null)
  }
})
