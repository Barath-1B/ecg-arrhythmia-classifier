import assert from 'node:assert/strict'
import { test } from 'node:test'
import { streamLines } from './serialStream.js'

// Mimics the parts of SerialPort that matter here: close() rejects while the
// stream is locked, a recoverable error yields a fresh stream, and a lost device
// has readable === null.
function fakePort() {
  const port = {
    calls: [],
    readable: null,
    async open() {
      port.calls.push('open')
      port.newStream()
    },
    async setSignals({ dataTerminalReady }) { port.calls.push(`dtr ${dataTerminalReady}`) },
    async close() {
      if (port.readable?.locked) throw new TypeError('stream is locked')
      port.calls.push('close')
    },
    newStream() {
      port.readable = new ReadableStream({
        start(c) { port.controller = c },
        cancel() { port.calls.push('cancel') },
      })
    },
    send(text) { port.controller.enqueue(new TextEncoder().encode(text)) },
    fail({ fatal }) {
      const { controller } = port
      if (fatal) port.readable = null
      else port.newStream()
      controller.error(new Error('read failed'))
    },
  }
  return port
}

const settle = () => new Promise(resolve => setTimeout(resolve, 10))

async function start(port) {
  const abort = new AbortController()
  const lines = []
  let finished
  await new Promise(onReady => {
    finished = streamLines(port, { signal: abort.signal, onReady, onLine: l => lines.push(l) })
  })
  return { abort, lines, finished }
}

test('resets the board, reads split lines, then cancels before closing', async () => {
  const port = fakePort()
  const { abort, lines, finished } = await start(port)
  port.send('51')
  port.send('2\r\n!\r\n4')
  await settle()
  assert.deepEqual(lines, ['512\r', '!\r'])
  abort.abort()
  await finished
  assert.deepEqual(port.calls, ['open', 'dtr false', 'dtr true', 'cancel', 'close'])
})

test('closes a port whose open() finishes after the abort', async () => {
  const port = fakePort()
  const abort = new AbortController()
  const open = port.open
  port.open = async () => { await settle(); await open() }
  const finished = streamLines(port, {
    signal: abort.signal, onReady: assert.fail, onLine: assert.fail,
  })
  abort.abort()
  await finished
  assert.equal(port.calls.at(-1), 'close')
})

test('never opens the port if already aborted', async () => {
  const port = fakePort()
  await streamLines(port, { signal: AbortSignal.abort() })
  assert.deepEqual(port.calls, [])
})

test('unplugging ends the stream and releases the port', async () => {
  const port = fakePort()
  const { lines, finished } = await start(port)
  port.fail({ fatal: true })
  await finished
  assert.deepEqual(lines, [])
  assert.equal(port.calls.at(-1), 'close')
})

test('a recoverable read error is reported as a corrupt line and reading resumes', async () => {
  const port = fakePort()
  const { abort, lines, finished } = await start(port)
  port.send('51')
  await settle()
  port.fail({ fatal: false })
  await settle()
  port.send('300\n')
  await settle()
  assert.deepEqual(lines, ['', '300'])
  abort.abort()
  await finished
  assert.equal(port.calls.at(-1), 'close')
})

test('an error thrown by onLine still releases the port', async () => {
  const port = fakePort()
  const finished = streamLines(port, {
    signal: new AbortController().signal,
    onReady: () => port.send('1\n'),
    onLine: () => { throw new Error('boom') },
  })
  await assert.rejects(finished, /boom/)
  assert.equal(port.calls.at(-1), 'close')
})
