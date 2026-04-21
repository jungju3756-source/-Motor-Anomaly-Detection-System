#include <WiFiNINA.h>
#include <Arduino_LSM6DSOX.h>

const char* SSID     = "13205-2.4GHz";
const char* PASSWORD = "10101010";
const char* SERVER   = "192.168.0.50";
const int   PORT     = 5000;

const int  SAMPLES     = 200;
const long INTERVAL_US = 5000;  // 200Hz
const long SEND_EVERY  = 3000;  // 3초마다

float ax[SAMPLES], ay[SAMPLES], az[SAMPLES];
unsigned long lastSend = 0;

void connectWiFi() {
    while (WiFi.begin(SSID, PASSWORD) != WL_CONNECTED) {
        delay(1000);
    }
}

void setup() {
    while (!IMU.begin()) { delay(1000); }
    connectWiFi();
}

void loop() {
    if (millis() - lastSend < SEND_EVERY) return;
    lastSend = millis();

    // WiFi 끊기면 재연결
    if (WiFi.status() != WL_CONNECTED) {
        connectWiFi();
    }

    // 샘플 수집
    for (int i = 0; i < SAMPLES; i++) {
        unsigned long t = micros();
        IMU.readAcceleration(ax[i], ay[i], az[i]);
        while (micros() - t < INTERVAL_US);
    }

    // CSV body 먼저 생성 (연결 전에 준비)
    String body = "";
    for (int i = 0; i < SAMPLES; i++) {
        body += String(ax[i], 4) + "," +
                String(ay[i], 4) + "," +
                String(az[i], 4) + "\n";
    }

    // 서버 연결
    WiFiClient client;
    if (!client.connect(SERVER, PORT)) return;

    // HTTP POST
    client.print("POST /predict HTTP/1.0\r\n");
    client.print("Host: "); client.print(SERVER); client.print("\r\n");
    client.print("Content-Type: text/plain\r\n");
    client.print("Content-Length: "); client.print(body.length()); client.print("\r\n\r\n");
    client.print(body);

    // 응답 대기
    unsigned long t = millis();
    while (millis() - t < 5000) {
        if (!client.connected()) break;
        delay(10);
    }
    client.stop();
}
