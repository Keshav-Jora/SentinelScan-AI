
#include <Servo.h>

// ==========================================
// SENTINELSCAN - Spatial Monitoring System
// Arduino Uno + HC-SR04 + SG90
// ==========================================

// Pin configuration
const byte TRIG_PIN = 9;
const byte ECHO_PIN = 10;
const byte SERVO_PIN = 6;

const byte BUZZER_PIN = 5;
const byte RED_LED_PIN = 3;
const byte GREEN_LED_PIN = 4;

// Buzzer configuration:
// true  = passive buzzer (uses tone())
// false = active buzzer (uses HIGH/LOW)
const bool PASSIVE_BUZZER = true;

// Detection configuration
const float DETECTION_CM = 30.0;
const float RESET_CM = 35.0;

// Servo scanning configuration
const int MIN_ANGLE = 20;
const int MAX_ANGLE = 160;
const int ANGLE_STEP = 5;

const unsigned long SCAN_INTERVAL_MS = 180;
const unsigned long SERVO_SETTLE_MS = 60;

// Ultrasonic configuration
const byte SAMPLE_COUNT = 3;
const unsigned long ECHO_TIMEOUT_US = 25000UL;
const float MIN_VALID_DISTANCE = 2.0;
const float MAX_VALID_DISTANCE = 400.0;

// Detection confirmation
const byte REQUIRED_CLOSE_READINGS = 3;

// Objects
Servo radarServo;

// State variables
int angleDeg = MIN_ANGLE;
int direction = 1;

unsigned long lastScanMs = 0;

byte closeReadings = 0;
bool alertActive = false;

// ==========================================
// BUZZER CONTROL
// ==========================================

void startBuzzer() {

  if (PASSIVE_BUZZER) {
    tone(BUZZER_PIN, 1000);
  } else {
    digitalWrite(BUZZER_PIN, HIGH);
  }

}

void stopBuzzer() {

  if (PASSIVE_BUZZER) {
    noTone(BUZZER_PIN);
  } else {
    digitalWrite(BUZZER_PIN, LOW);
  }

}

// ==========================================
// LED CONTROL
// ==========================================

void updateLEDs(bool detected) {

  digitalWrite(RED_LED_PIN, detected ? HIGH : LOW);
  digitalWrite(GREEN_LED_PIN, detected ? LOW : HIGH);

}

// ==========================================
// ALERT CONTROL
// ==========================================

void setAlert(bool active) {

  if (alertActive == active) {
    return;
  }

  alertActive = active;

  if (active) {

    startBuzzer();
    updateLEDs(true);

    Serial.println("EVENT:DETECTED");

  } else {

    stopBuzzer();
    updateLEDs(false);

    Serial.println("SYSTEM:RESET");

  }

}

// ==========================================
// SINGLE ULTRASONIC READING
// ==========================================

float readSingleDistanceCm() {

  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(3);

  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);

  digitalWrite(TRIG_PIN, LOW);

  unsigned long duration =
      pulseIn(ECHO_PIN, HIGH, ECHO_TIMEOUT_US);

  if (duration == 0) {
    return -1.0;
  }

  float distance = (duration * 0.0343) / 2.0;

  if (distance < MIN_VALID_DISTANCE ||
      distance > MAX_VALID_DISTANCE) {
    return -1.0;
  }

  return distance;

}

// ==========================================
// MEDIAN FILTER
// ==========================================

float readFilteredDistanceCm() {

  float samples[SAMPLE_COUNT];
  byte validCount = 0;

  for (byte i = 0; i < SAMPLE_COUNT; i++) {

    float value = readSingleDistanceCm();

    if (value > 0.0) {
      samples[validCount] = value;
      validCount++;
    }

    delay(5);

  }

  // Require at least two valid readings.
  if (validCount < 2) {
    return -1.0;
  }

  // Sort valid readings.
  for (byte i = 0; i < validCount - 1; i++) {

    for (byte j = i + 1; j < validCount; j++) {

      if (samples[i] > samples[j]) {

        float temp = samples[i];
        samples[i] = samples[j];
        samples[j] = temp;

      }

    }

  }

  // Return median.
  if (validCount % 2 == 1) {

    return samples[validCount / 2];

  }

  return (
      samples[(validCount / 2) - 1] +
      samples[validCount / 2]
  ) / 2.0;

}

// ==========================================
// DETECTION LOGIC
// ==========================================

void processDetection(float distance) {

  if (distance < 0.0) {

    closeReadings = 0;
    return;

  }

  if (!alertActive && distance < DETECTION_CM) {

    if (closeReadings < REQUIRED_CLOSE_READINGS) {
      closeReadings++;
    }

    if (closeReadings >= REQUIRED_CLOSE_READINGS) {

      closeReadings = 0;
      setAlert(true);

    }

  }

  else if (distance >= RESET_CM) {

    closeReadings = 0;

    if (alertActive) {
      setAlert(false);
    }

  }

  else if (distance >= DETECTION_CM) {

    closeReadings = 0;

  }

}

// ==========================================
// SERVO SCANNING
// ==========================================

void updateServoAngle() {

  angleDeg += direction * ANGLE_STEP;

  if (angleDeg >= MAX_ANGLE) {

    angleDeg = MAX_ANGLE;
    direction = -1;

  }

  else if (angleDeg <= MIN_ANGLE) {

    angleDeg = MIN_ANGLE;
    direction = 1;

  }

}

// ==========================================
// SETUP
// ==========================================

void setup() {

  Serial.begin(9600);

  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(RED_LED_PIN, OUTPUT);
  pinMode(GREEN_LED_PIN, OUTPUT);

  digitalWrite(TRIG_PIN, LOW);

  stopBuzzer();
  updateLEDs(false);

  radarServo.attach(SERVO_PIN);
  radarServo.write(angleDeg);

  delay(500);

  lastScanMs = millis();

  Serial.println("SENTINELSCAN:READY");

}

// ==========================================
// MAIN LOOP
// ==========================================

void loop() {

  unsigned long currentTime = millis();

  if (currentTime - lastScanMs < SCAN_INTERVAL_MS) {
    return;
  }

  lastScanMs = currentTime;

  // Position servo.
  radarServo.write(angleDeg);

  // Allow servo movement to settle.
  delay(SERVO_SETTLE_MS);

  // Measure distance.
  float distance = readFilteredDistanceCm();

  // Send angle to Python.
  Serial.print("ANGLE:");
  Serial.println(angleDeg);

  // Send valid distance.
  if (distance > 0.0) {

    Serial.print("DISTANCE:");
    Serial.println(distance, 1);

  }

  // Process detection.
  processDetection(distance);

  // Continue scanning.
  updateServoAngle();

}
