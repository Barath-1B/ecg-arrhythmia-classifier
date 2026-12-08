import { createLineSplitter } from './ecgSerial.js'

const BAUD_RATE = 115200
// About 9 s of data. The 255-byte default holds 0.1 s, so a busy or hidden tab
// would lose samples. This must hold more than the recorder's 2 s silence limit:
// then any stall long enough to lose data also aborts the recording.
const BUFFER_BYTES = 16384
const RESET_PULSE_MS = 100

// Opens a Web Serial port, resets the UNO, and passes each line to onLine until
// `signal` aborts or the device is lost. The port is closed before this settles.
// onReady runs once the board has been reset, before any line.
export async function streamLines(port, { signal, onReady, onLine }) {
  if (signal.aborted) return
  await port.open({ baudRate: BAUD_RATE, bufferSize: BUFFER_BYTES })
  try {
    await resetBoard(port)
    if (signal.aborted) return
    onReady()
    while (port.readable && !signal.aborted) {
      const failed = await readUntilError(port.readable.getReader(), signal, onLine)
      // After a recoverable error, such as a buffer overrun, the port offers a new
      // stream. Bytes were lost, so report a corrupt line instead of carrying on
      // silently. After a fatal error, such as unplugging, readable is null.
      if (!failed) break
      if (port.readable && !signal.aborted) onLine('')
    }
  } finally {
    await port.close().catch(() => {}) // rejects if the device is already gone
  }
}

// The UNO resets when DTR goes from off to on. The Web Serial spec does not say
// whether open() does that, so do it explicitly.
async function resetBoard(port) {
  try {
    await port.setSignals({ dataTerminalReady: false })
    await new Promise(resolve => setTimeout(resolve, RESET_PULSE_MS))
    await port.setSignals({ dataTerminalReady: true })
  } catch {
    // Not every driver supports it. If the board did not reset, the boot timeout
    // reports that.
  }
}

// Resolves to true if reading failed, false if the stream ended or was cancelled.
async function readUntilError(reader, signal, onLine) {
  let cancelled
  const cancel = () => { cancelled = reader.cancel().catch(() => {}) }
  signal.addEventListener('abort', cancel)

  const decoder = new TextDecoder()
  const splitLines = createLineSplitter()
  try {
    for (;;) {
      const chunk = await reader.read().catch(() => null)
      if (!chunk) return true
      if (chunk.done) return false
      for (const line of splitLines(decoder.decode(chunk.value, { stream: true }))) onLine(line)
    }
  } finally {
    signal.removeEventListener('abort', cancel)
    await cancelled
    reader.releaseLock() // close() rejects while the stream is locked
  }
}
