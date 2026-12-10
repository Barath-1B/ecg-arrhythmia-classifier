import React, { useState, useRef, useEffect } from 'react'
import ResultsDisplay from '../components/ResultsDisplay'
import { analyzeECG } from '../services/api'
import { saveAnalysis } from '../services/storage'
import {
  FS, SETTLE_SAMPLES, CLIP_WARN_FRACTION, MIN_SECONDS, MAX_SECONDS,
  DEFAULT_SECONDS, DEFAULT_GAIN, DEFAULT_VREF_MV,
  Recorder, buildCsv, clippedFraction, validateSettings,
} from '../utils/ecgSerial'
import { streamLines } from '../utils/serialStream'
import '../styles/components.css'

const TRACE_SECONDS = 5
const TRACE_SAMPLES = TRACE_SECONDS * FS
const MIN_TRACE_SPAN = 50 // ADC counts, so noise on a flat line is not blown up

const PHASE_LABEL = {
  idle: 'Not connected',
  connecting: 'Connecting',
  wait_boot: 'Waiting for the board',
  settling: 'Settling, keep still',
  recording: 'Recording, keep still',
  closing: 'Disconnecting',
}
const ELECTRODE_LABEL = { unknown: 'No signal yet', on: 'Attached', off: 'Off: check the pads' }

function connectErrorMessage(err) {
  if (err.name === 'NotFoundError') return '' // the port picker was cancelled
  if (err.name === 'NetworkError' || err.name === 'InvalidStateError') {
    return 'Could not open the port. It may be in use: close the Arduino Serial Monitor and any other tab or program using the board, then try again.'
  }
  return `Could not connect: ${err.message}`
}

// trace holds ADC values, with null where a sample is missing.
function drawTrace(canvas, trace) {
  const scale = window.devicePixelRatio || 1
  const width = Math.round(canvas.clientWidth * scale)
  const height = Math.round(canvas.clientHeight * scale)
  if (canvas.width !== width) canvas.width = width
  if (canvas.height !== height) canvas.height = height

  const ctx = canvas.getContext('2d')
  const style = getComputedStyle(canvas)
  ctx.clearRect(0, 0, width, height)

  ctx.strokeStyle = style.borderTopColor
  ctx.lineWidth = scale
  ctx.beginPath()
  for (let s = 1; s < TRACE_SECONDS; s++) {
    const x = s / TRACE_SECONDS * width
    ctx.moveTo(x, 0)
    ctx.lineTo(x, height)
  }
  ctx.stroke()

  const visible = trace.slice(-TRACE_SAMPLES)
  const values = visible.filter(v => v !== null)
  if (values.length === 0) return
  const min = Math.min(...values)
  const max = Math.max(...values)
  const span = Math.max(max - min, MIN_TRACE_SPAN) * 1.1
  const middle = (min + max) / 2

  ctx.strokeStyle = style.color
  ctx.lineWidth = 1.5 * scale
  ctx.beginPath()
  let penDown = false
  visible.forEach((v, i) => {
    if (v !== null) {
      const x = width - (visible.length - 1 - i) / TRACE_SAMPLES * width
      const y = height / 2 - (v - middle) / span * height
      if (penDown) ctx.lineTo(x, y)
      else ctx.moveTo(x, y)
    }
    penDown = v !== null
  })
  ctx.stroke()
}

function downloadFile(file) {
  const url = URL.createObjectURL(file)
  const a = document.createElement('a')
  a.href = url
  a.download = file.name
  a.click()
  URL.revokeObjectURL(url)
}

export default function LivePage() {
  const [patientId, setPatientId] = useState('')
  const [seconds, setSeconds] = useState(String(DEFAULT_SECONDS))
  const [gain, setGain] = useState(String(DEFAULT_GAIN))
  const [vrefMv, setVrefMv] = useState(String(DEFAULT_VREF_MV))

  const [phase, setPhase] = useState('idle')
  const [electrodes, setElectrodes] = useState('unknown')
  const [secondsLeft, setSecondsLeft] = useState(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const [recording, setRecording] = useState(null)
  const [analyzing, setAnalyzing] = useState(false)
  const [report, setReport] = useState(null)

  const abortRef = useRef(null)
  const traceRef = useRef([])
  const canvasRef = useRef(null)

  const supported = 'serial' in navigator
  const active = phase !== 'idle'

  // Aborting makes streamLines release the port, whatever it is waiting for.
  useEffect(() => () => abortRef.current?.abort(), [])

  useEffect(() => {
    if (!active) return
    let frame = requestAnimationFrame(function draw() {
      if (canvasRef.current) drawTrace(canvasRef.current, traceRef.current)
      frame = requestAnimationFrame(draw)
    })
    return () => cancelAnimationFrame(frame)
  }, [active])

  async function connect(e) {
    e.preventDefault()
    if (active || recording) return
    setNotice('')
    const settings = { seconds: Number(seconds), gain: Number(gain), vrefMv: Number(vrefMv) }
    const invalid = validateSettings(settings)
    setError(invalid)
    if (invalid) return

    const controller = new AbortController()
    const { signal } = controller
    abortRef.current = controller
    traceRef.current = []
    setPhase('connecting')
    let recorder

    function showProgress() {
      if (signal.aborted) return
      setElectrodes(recorder.electrodes)
      if (recorder.finished) {
        // Keep the result before closing the port, in case closing goes wrong.
        if (recorder.phase === 'done') setRecording(finishRecording(recorder, settings))
        else setError(recorder.message)
        setPhase('closing')
        controller.abort()
        return
      }
      setPhase(recorder.phase)
      const remaining = {
        settling: SETTLE_SAMPLES - recorder.settled,
        recording: recorder.target - recorder.samples.length,
      }[recorder.phase]
      setSecondsLeft(remaining === undefined ? null : Math.ceil(remaining / FS))
    }

    try {
      const port = await navigator.serial.requestPort()
      await streamLines(port, {
        signal,
        onReady() {
          recorder = new Recorder(settings.seconds, performance.now())
          const timer = setInterval(() => {
            recorder.tick(performance.now())
            showProgress()
          }, 250)
          signal.addEventListener('abort', () => clearInterval(timer))
        },
        onLine(line) {
          const parsed = recorder.feed(line, performance.now())
          if (parsed && parsed.type !== 'boot') {
            const trace = traceRef.current
            trace.push(parsed.type === 'sample' ? parsed.value : null)
            if (trace.length > 2 * TRACE_SAMPLES) trace.splice(0, TRACE_SAMPLES)
          }
          if (recorder.finished) showProgress()
        },
      })
      if (!signal.aborted) {
        setError('The board was disconnected. Check the USB cable, then connect again.')
      }
    } catch (err) {
      if (!signal.aborted) setError(connectErrorMessage(err))
    } finally {
      controller.abort()
      setPhase('idle')
      setElectrodes('unknown')
      setSecondsLeft(null)
    }
  }

  function finishRecording(recorder, settings) {
    const { samples, rate } = recorder
    const stamp = new Date().toISOString().slice(0, 19).replace(/:/g, '-')
    const csv = buildCsv(samples, settings.vrefMv, settings.gain)
    return {
      file: new File([csv], `ecg_recording_${stamp}.csv`, { type: 'text/csv' }),
      seconds: settings.seconds,
      rate,
      clipped: clippedFraction(samples, settings.vrefMv),
    }
  }

  function stop() {
    abortRef.current.abort()
    setPhase('closing')
    setNotice('Stopped. An unfinished recording is not kept.')
  }

  async function analyze() {
    setAnalyzing(true)
    setError('')
    try {
      const result = await analyzeECG(recording.file, patientId.trim(), FS)
      setReport(result)
      try {
        saveAnalysis(result)
      } catch {
        setError('The result could not be saved to History. Download the report to keep it.')
      }
    } catch (err) {
      setError(`Analysis failed. Your recording is still here, so you can try again or download it. If it keeps failing, check that the backend is running. (${err.message})`)
    } finally {
      setAnalyzing(false)
    }
  }

  function reset() {
    setRecording(null)
    setReport(null)
    setError('')
    setNotice('')
    traceRef.current = []
    if (canvasRef.current) drawTrace(canvasRef.current, [])
  }

  const settingsLocked = active || recording !== null

  return (
    <div className="live-page">
      <h1>Live Recording</h1>

      <div className="warning-box" role="note" aria-label="Safety and limitations">
        <ul>
          <li>
            <strong>Run the laptop on battery.</strong> Keep it, and anything connected to it,
            unplugged from the mains while electrodes are attached.
          </li>
          <li><strong>Do not use</strong> on anyone with a pacemaker or ICD.</li>
          <li>For screening and education only. This is not a diagnosis.</li>
          <li>
            <strong>AFib is likely to be missed on this device</strong>, based on simulation. A &ldquo;Normal&rdquo; result does
            not rule it out.
          </li>
          <li>
            <strong>ST and &ldquo;Possible MI&rdquo; results from the AD8232 are unreliable in
            either direction.</strong> Its filters distort the ST segment, so a warning may be
            false, and no warning does not rule out a heart attack. For chest pain or other
            symptoms, get emergency help whatever this page says.
          </li>
        </ul>
      </div>

      {!supported && (
        <div className="card" role="status">
          Live recording is not available in this browser. It needs desktop Chrome or Edge, with
          this page opened on localhost or over HTTPS.
        </div>
      )}

      {supported && !report && (
        <>
          <form className="card" onSubmit={connect} noValidate aria-label="Recording settings">
            <div className="live-fields">
              <div className="form-group">
                <label htmlFor="livePatientId">Patient ID (optional)</label>
                <input
                  id="livePatientId"
                  type="text"
                  placeholder="e.g. P001"
                  value={patientId}
                  onChange={e => setPatientId(e.target.value)}
                  maxLength={50}
                  disabled={analyzing}
                />
              </div>
              <div className="form-group">
                <label htmlFor="liveSeconds">Duration (seconds)</label>
                <input
                  id="liveSeconds"
                  type="number"
                  min={MIN_SECONDS}
                  max={MAX_SECONDS}
                  value={seconds}
                  onChange={e => setSeconds(e.target.value)}
                  disabled={settingsLocked}
                />
              </div>
              <div className="form-group">
                <label htmlFor="liveGain">Amplifier gain</label>
                <input
                  id="liveGain"
                  type="number"
                  min="0"
                  step="any"
                  value={gain}
                  onChange={e => setGain(e.target.value)}
                  disabled={settingsLocked}
                />
              </div>
              <div className="form-group">
                <label htmlFor="liveVref">ADC reference (millivolts)</label>
                <input
                  id="liveVref"
                  type="number"
                  min="0"
                  step="any"
                  value={vrefMv}
                  onChange={e => setVrefMv(e.target.value)}
                  disabled={settingsLocked}
                />
              </div>
            </div>
            {!recording && (
              active ? (
                <button
                  key="stop"
                  type="button"
                  className="btn btn-danger"
                  onClick={stop}
                  disabled={phase === 'connecting' || phase === 'closing'}
                >
                  Stop
                </button>
              ) : (
                <button key="connect" type="submit" className="btn btn-primary">
                  Connect and record
                </button>
              )
            )}
          </form>

          <div className="card">
            <div className="stats-row">
              <div className="stat-card" role="status">
                <div className="stat-label">Status</div>
                <div className="live-value">
                  {recording ? 'Recording complete' : PHASE_LABEL[phase]}
                </div>
              </div>
              <div className="stat-card" role="status">
                <div className="stat-label">Electrodes</div>
                <div className="live-value">{active ? ELECTRODE_LABEL[electrodes] : '—'}</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Time left</div>
                <div className="live-value">{secondsLeft === null ? '—' : `${secondsLeft} s`}</div>
              </div>
            </div>
            <canvas
              ref={canvasRef}
              className="live-canvas"
              role="img"
              aria-label={`Live ECG waveform, last ${TRACE_SECONDS} seconds. Recording status and electrode contact are given in text above.`}
            />
            <div className="metric-target">
              Last {TRACE_SECONDS} seconds, one grid line per second. Height is scaled to fit.
              Keep this tab visible while recording.
            </div>
          </div>
        </>
      )}

      {notice && <div className="file-info" role="status">{notice}</div>}
      {error && <div className="error-box" role="alert">{error}</div>}

      {recording && (
        <div className="card">
          <div className="card-title">Recording</div>
          <p>
            {recording.seconds} s recorded, measured at {recording.rate.toFixed(1)} Hz.
            {!report && ' Leaving this page discards it, so download it if you want to keep it.'}
          </p>
          {recording.clipped > CLIP_WARN_FRACTION && (
            <div className="warning-box" role="alert">
              <strong>Clipped signal:</strong> {(recording.clipped * 100).toFixed(1)}% of samples
              hit the amplifier&rsquo;s limits, so the result may be unreliable. Check the
              electrodes, keep still and record again. If it keeps happening, the heartbeat may be
              too tall for this amplifier: try a different electrode position.
            </div>
          )}
          <div className="action-row">
            {!report && (
              <button
                className="btn btn-primary"
                onClick={analyze}
                disabled={analyzing}
                aria-busy={analyzing}
              >
                {analyzing ? 'Analyzing…' : 'Analyze ECG'}
              </button>
            )}
            <button className="btn btn-secondary" onClick={() => downloadFile(recording.file)}>
              Download CSV
            </button>
            {!report && (
              <button className="btn btn-secondary" onClick={reset} disabled={analyzing}>
                Discard and record again
              </button>
            )}
          </div>
        </div>
      )}

      {report && <ResultsDisplay report={report} onNewAnalysis={reset} />}
    </div>
  )
}
