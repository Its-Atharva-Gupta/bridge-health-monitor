// BACKUP ONLY. The Uno still has its original program and calibration: do not upload this
// unless that is lost. Written without the board at hand, so it is untested.
// Sends "load,temp,rh" 10 times a second at 115200 baud. load is the raw HX711 value.
// If load never changes, swap HX_DT and HX_SCK.
const byte HX_DT = 4, HX_SCK = 5, DHT_PIN = 6;
float temp = NAN, rh = NAN;
unsigned long lastDht = 0;

long readHX() {
  unsigned long t = millis();
  while (digitalRead(HX_DT)) if (millis() - t > 300) return 0x7FFFFFFF;
  unsigned long v = 0;
  noInterrupts();
  for (byte i = 0; i < 24; i++) {
    digitalWrite(HX_SCK, HIGH); delayMicroseconds(1);
    v = (v << 1) | digitalRead(HX_DT);
    digitalWrite(HX_SCK, LOW); delayMicroseconds(1);
  }
  digitalWrite(HX_SCK, HIGH); delayMicroseconds(1); digitalWrite(HX_SCK, LOW);
  interrupts();
  if (v & 0x800000UL) v |= 0xFF000000UL;
  return (long)v;
}

bool readDHT() {                       // DHT11
  byte d[5] = {0, 0, 0, 0, 0};
  pinMode(DHT_PIN, OUTPUT); digitalWrite(DHT_PIN, LOW); delay(20);
  pinMode(DHT_PIN, INPUT_PULLUP);
  if (!pulseIn(DHT_PIN, HIGH, 1000)) return false;
  for (byte i = 0; i < 40; i++) {
    unsigned long us = pulseIn(DHT_PIN, HIGH, 1000);
    if (!us) return false;
    d[i / 8] = (d[i / 8] << 1) | (us > 48);
  }
  if ((byte)(d[0] + d[1] + d[2] + d[3]) != d[4]) return false;
  rh = d[0] + d[1] * 0.1; temp = d[2] + (d[3] & 0x7F) * 0.1;
  return true;
}

void setup() {
  pinMode(HX_DT, INPUT); pinMode(HX_SCK, OUTPUT); digitalWrite(HX_SCK, LOW);
  Serial.begin(115200);
}

void loop() {
  if (millis() - lastDht > 2500) { lastDht = millis(); readDHT(); }
  long v = readHX();
  if (v == 0x7FFFFFFF) { Serial.println("HX711 not ready"); return; }
  Serial.print(v); Serial.print(','); Serial.print(temp); Serial.print(','); Serial.println(rh);
}
