// Two-road IR intersection — finite state machine + EMERGENCY / VIP override.
//
// Normal-mode rules (see lofic-fix.txt):
//   * No vehicle on either road            -> both RED (idle).
//   * Vehicle on one road only             -> that road GREEN, other RED,
//                                             held GREEN while the vehicle stays.
//   * Vehicles on both roads               -> alternate GREEN every 5 s.
//   * A road empties during alternation    -> the busy road stays GREEN, stop
//                                             alternating.
//
// Emergency: the Python siren detector sends a serial command to force one road
//   green for an approaching emergency / VIP vehicle; the other road is held red
//   until the host clears it.
//
// Serial protocol (9600 baud), one command char per message:
//   'E' -> EMERGENCY on ROAD 1 (default corridor)   -> reply "ACK:E1"
//   '1' -> EMERGENCY on ROAD 1                       -> reply "ACK:E1"
//   '2' -> EMERGENCY on ROAD 2                       -> reply "ACK:E2"
//   'C' -> CLEAR: leave emergency, both roads red    -> reply "ACK:C"
//   'S' -> STATUS query                              -> reply "MODE:..."

// ==============================
// ROAD 1
// ==============================
int irSensor1 = 8;
int greenLED1 = 2;
int yellowLED1 = 3;
int redLED1 = 4;

// ==============================
// ROAD 2
// ==============================
int irSensor2 = 9;
int greenLED2 = 5;
int yellowLED2 = 6;
int redLED2 = 7;

int buzzer = 12;

// Both IR modules read LOW when a vehicle is present (active-LOW). If a sensor
// is wired the opposite way, change its DETECTED value to HIGH.
const int DETECTED1 = LOW;
const int DETECTED2 = LOW;

const unsigned long GREEN_TIME_MS = 5000;  // fair share when both roads are busy
const int YELLOW_TIME_MS = 2000;           // yellow ramp duration

// ---- Finite state machine -------------------------------------------------
enum State { IDLE, R1_GREEN, R2_GREEN };
State state = IDLE;
unsigned long phaseStart = 0;      // millis() when the current GREEN phase began

bool emergencyMode = false;        // serial-forced priority override active?
int  emergencyRoad = 0;            // which road has priority (1 or 2)
int  lastCar1 = -1;                // for change-only serial logging
int  lastCar2 = -1;

// Drive one road's three lamps in a single call: green, yellow, red.
void setRoad1(int g, int y, int r) {
  digitalWrite(greenLED1, g);
  digitalWrite(yellowLED1, y);
  digitalWrite(redLED1, r);
}
void setRoad2(int g, int y, int r) {
  digitalWrite(greenLED2, g);
  digitalWrite(yellowLED2, y);
  digitalWrite(redLED2, r);
}

void beep(int ms) {
  digitalWrite(buzzer, HIGH);
  delay(ms);
  digitalWrite(buzzer, LOW);
}

// Debounced read: sample a few times so a noisy sensor can't flip the state on a
// single stray reading (this is what caused the "flash green then red" glitch).
bool carPresent(int pin, int detectedLevel) {
  int hits = 0;
  for (int i = 0; i < 5; i++) {
    if (digitalRead(pin) == detectedLevel) hits++;
    delayMicroseconds(500);
  }
  return hits >= 3;   // majority of samples say "vehicle"
}

// ---- lamp ramps -----------------------------------------------------------
void rampToRed(int road) {
  if (road == 1) {
    setRoad1(LOW, HIGH, LOW);
    delay(YELLOW_TIME_MS);
    setRoad1(LOW, LOW, HIGH);
  } else if (road == 2) {
    setRoad2(LOW, HIGH, LOW);
    delay(YELLOW_TIME_MS);
    setRoad2(LOW, LOW, HIGH);
  }
}
void rampToGreen(int road) {
  if (road == 1) {
    setRoad1(LOW, HIGH, LOW);
    delay(YELLOW_TIME_MS);
    setRoad1(HIGH, LOW, LOW);
  } else if (road == 2) {
    setRoad2(LOW, HIGH, LOW);
    delay(YELLOW_TIME_MS);
    setRoad2(HIGH, LOW, LOW);
  }
}

// ---- state transitions ----------------------------------------------------
void enterIdle() {
  if (state == R1_GREEN) rampToRed(1);
  else if (state == R2_GREEN) rampToRed(2);
  else { setRoad1(LOW, LOW, HIGH); setRoad2(LOW, LOW, HIGH); }
  state = IDLE;
}

void enterR1() {
  if (state == R1_GREEN) { phaseStart = millis(); return; }   // already green
  if (state == R2_GREEN) rampToRed(2);   // close the other road first
  rampToGreen(1);
  beep(200);
  state = R1_GREEN;
  phaseStart = millis();
}

void enterR2() {
  if (state == R2_GREEN) { phaseStart = millis(); return; }
  if (state == R1_GREEN) rampToRed(1);
  rampToGreen(2);
  beep(200);
  state = R2_GREEN;
  phaseStart = millis();
}

void setup() {
  pinMode(irSensor1, INPUT);
  pinMode(greenLED1, OUTPUT);
  pinMode(yellowLED1, OUTPUT);
  pinMode(redLED1, OUTPUT);

  pinMode(irSensor2, INPUT);
  pinMode(greenLED2, OUTPUT);
  pinMode(yellowLED2, OUTPUT);
  pinMode(redLED2, OUTPUT);

  pinMode(buzzer, OUTPUT);
  Serial.begin(9600);

  // DEFAULT — idle: both roads RED.
  setRoad1(LOW, LOW, HIGH);
  setRoad2(LOW, LOW, HIGH);
  state = IDLE;
  Serial.println("READY");
}

// Force one road green for an emergency vehicle, hold the other red.
void startEmergency(int road) {
  emergencyMode = true;
  emergencyRoad = road;
  if (road == 2) {
    setRoad2(HIGH, LOW, LOW);
    setRoad1(LOW, LOW, HIGH);
    state = R2_GREEN;
    Serial.println("ACK:E2");
  } else {
    setRoad1(HIGH, LOW, LOW);
    setRoad2(LOW, LOW, HIGH);
    state = R1_GREEN;
    Serial.println("ACK:E1");
  }
  beep(200);
}

// Process any pending serial commands from the Python detector.
void handleSerial() {
  while (Serial.available() > 0) {
    char c = Serial.read();

    if (c == 'E' || c == '1') {          // EMERGENCY on Road 1 (default)
      startEmergency(1);
    }
    else if (c == '2') {                 // EMERGENCY on Road 2
      startEmergency(2);
    }
    else if (c == 'C') {                 // CLEAR: leave emergency, back to idle
      emergencyMode = false;
      emergencyRoad = 0;
      setRoad1(LOW, LOW, HIGH);
      setRoad2(LOW, LOW, HIGH);
      state = IDLE;
      Serial.println("ACK:C");
    }
    else if (c == 'S') {                 // STATUS query
      if (emergencyMode) {
        Serial.print("MODE:EMERGENCY R");
        Serial.println(emergencyRoad);
      } else {
        Serial.println("MODE:NORMAL");
      }
    }
    // ignore anything else (e.g. stray newlines)
  }
}

void loop() {
  handleSerial();

  // While a convoy has priority, the IR sensors are ignored — the forced road
  // stays green until the host sends 'C'.
  if (emergencyMode) {
    delay(50);
    return;
  }

  bool car1 = carPresent(irSensor1, DETECTED1);
  bool car2 = carPresent(irSensor2, DETECTED2);

  // Log only when the (debounced) presence changes, keeping the serial line clean.
  if ((int)car1 != lastCar1 || (int)car2 != lastCar2) {
    Serial.print("Car R1: "); Serial.print(car1);
    Serial.print("  Car R2: "); Serial.println(car2);
    lastCar1 = car1;
    lastCar2 = car2;
  }

  // ---- FSM: one clear transition per state, no conflicting conditions ----
  switch (state) {
    case IDLE:
      // Nothing green. Turn green only for a road that actually has a vehicle.
      if (car1)      enterR1();   // (if both, start with R1)
      else if (car2) enterR2();
      // else: stay idle, both red.
      break;

    case R1_GREEN:
      if (!car1 && !car2)      enterIdle();                    // all clear
      else if (!car1 && car2)  enterR2();                      // R1 emptied
      else if (car1 && car2 && millis() - phaseStart >= GREEN_TIME_MS)
                               enterR2();                      // fair-share swap
      // else: keep R1 green (car1 still there, no swap due yet)
      break;

    case R2_GREEN:
      if (!car1 && !car2)      enterIdle();                    // all clear
      else if (!car2 && car1)  enterR1();                      // R2 emptied
      else if (car1 && car2 && millis() - phaseStart >= GREEN_TIME_MS)
                               enterR1();                      // fair-share swap
      // else: keep R2 green
      break;
  }

  delay(50);
}
