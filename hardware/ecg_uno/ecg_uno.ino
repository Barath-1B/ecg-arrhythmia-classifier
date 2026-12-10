/*
 * AD8232 ECG front end -> Arduino UNO -> USB serial, 360 samples per second.
 *
 * Output (115200 baud, one line per sample):
 *   # ecg-uno fs=360 adc_max=1023   once at boot
 *   0..1023                         raw ADC reading
 *   !                               an electrode is off
 *   # overrun                       at least one sample was missed
 *
 * Wiring, safety and calibration: see ../README.md
 * Screening and education only. NOT a medical device.
 */

const byte ECG_PIN      = A0;  // AD8232 OUTPUT
const byte LO_PLUS_PIN  = 10;  // AD8232 LO+
const byte LO_MINUS_PIN = 11;  // AD8232 LO-

// 16 MHz / 8 / (5555 + 1) = 359.97 Hz. The rhythm features are computed from
// sample counts, so the rate comes from a hardware timer, never from delay().
const unsigned int TIMER_TOP = 5555;

volatile byte pendingTicks = 0;

ISR(TIMER1_COMPA_vect) {
  if (pendingTicks < 255) pendingTicks++;
}

void setup() {
  pinMode(LO_PLUS_PIN, INPUT);
  pinMode(LO_MINUS_PIN, INPUT);

  Serial.begin(115200);
  Serial.println();  // end any partial line left over from the reset
  Serial.println(F("# ecg-uno fs=360 adc_max=1023"));
  Serial.flush();

  analogRead(ECG_PIN);  // the first conversion after power-up is unreliable

  noInterrupts();
  TCCR1A = 0;
  TCCR1B = 0;
  TCNT1  = 0;
  OCR1A  = TIMER_TOP;
  TIFR1  = _BV(OCF1A);              // clear any stale match
  TIMSK1 = _BV(OCIE1A);
  TCCR1B = _BV(WGM12) | _BV(CS11);  // CTC mode, clock / 8; starts the timer
  interrupts();
}

void loop() {
  noInterrupts();
  byte ticks = pendingTicks;
  pendingTicks = 0;
  interrupts();

  if (ticks == 0) return;
  if (ticks > 1) Serial.println(F("# overrun"));

  // One sample is at most 6 bytes (0.5 ms) plus a 0.1 ms conversion, against a
  // 2.8 ms period, so the serial buffer drains fully between samples.
  if (digitalRead(LO_PLUS_PIN) == HIGH || digitalRead(LO_MINUS_PIN) == HIGH) {
    Serial.println('!');
  } else {
    Serial.println(analogRead(ECG_PIN));
  }
}
