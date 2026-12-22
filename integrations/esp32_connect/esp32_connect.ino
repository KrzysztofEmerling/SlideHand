#include <WiFi.h>

const char* WIFI_SSID = "Chamster_net";
const char* WIFI_PASSWORD = "admin1234";

// PC IP address
IPAddress serverIP(10, 207, 65, 104);  // EDIT IP!!!
const uint16_t serverPort = 5000;

WiFiClient client;

unsigned long lastSend = 0;
unsigned long lastConnectAttempt = 0;
unsigned long counter = 0;

const unsigned long SEND_INTERVAL_MS = 1000;
const unsigned long RETRY_INTERVAL_MS = 3000;

void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) {
    return;
  }

  Serial.print("Connecting to hotspot: ");
  Serial.println(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("\nWi-Fi connected");
  Serial.print("ESP32 IP: ");
  Serial.println(WiFi.localIP());

  Serial.print("Mac server IP: ");
  Serial.println(serverIP);
}

void connectTCP() {
  if (client.connected()) {
    return;
  }

  client.stop();

  if (millis() - lastConnectAttempt < RETRY_INTERVAL_MS) {
    return;
  }

  lastConnectAttempt = millis();

  Serial.print("Connecting to TCP server... ");

  if (client.connect(serverIP, serverPort)) {
    Serial.println("connected");
    client.println("ESP32 connected");
  } else {
    Serial.println("failed; retrying");
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);

  connectWiFi();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    client.stop();
    connectWiFi();
  }

  connectTCP();

  if (client.connected()) {// &&
      // millis() - lastSend >= SEND_INTERVAL_MS) {
    lastSend = millis();

    // Example float
    float exampleValue = 20.0 + (counter % 100) * 0.1;

    char message[100];
    snprintf(
      message,
      sizeof(message),
      "count=%lu,value=%.2f",
      (unsigned long)counter,
      exampleValue
    );

    client.println(message);

    Serial.print("Sent: ");
    Serial.println(message);

    counter++;
  }

  // delay(10);
}
