/*
  ESP32-CAM (AI Thinker) - Punto de acceso WiFi + video + controles en vivo
  Placa en Arduino IDE: "AI Thinker ESP32-CAM"

  Uso:
    1) Sube el codigo (GPIO0 a GND solo para subir; luego quitalo y pulsa RESET).
    2) Desde tu celular o PC conectate a la red WiFi:  ESP32-CAM  (clave: 12345678)
    3) Abre en el navegador:  http://192.168.4.1
       (el video va por http://192.168.4.1:81/stream)

  Desde la pagina puedes cambiar resolucion, calidad JPEG, brillo, contraste,
  saturacion, espejo/volteo, balance de blancos, exposicion y el flash (LED).

  Si da error en pin_sccb_sda / pin_sccb_scl (core 2.x antiguo),
  cambia "sccb" por "sscb" en esas dos lineas.
*/

#include "esp_camera.h"
#include <WiFi.h>
#include "esp_http_server.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

// ====== RED WIFI QUE CREA LA ESP32-CAM ======
const char* AP_SSID     = "ESP32-CAM";
const char* AP_PASSWORD = "12345678";   // minimo 8 caracteres
const int   AP_CHANNEL  = 6;            // canal 1-13 (prueba otro si hay interferencia)

// ====== PINES AI THINKER ======
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22
#define FLASH_LED_PIN      4

#define PART_BOUNDARY "123456789000000000000987654321"
static const char* STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char* STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

httpd_handle_t index_httpd  = NULL;
httpd_handle_t stream_httpd = NULL;

// ---------- Utilidades ----------
static const char* frameSizeName(framesize_t fs) {
  switch (fs) {
    case FRAMESIZE_QQVGA: return "qqvga";
    case FRAMESIZE_QVGA:  return "qvga";
    case FRAMESIZE_CIF:   return "cif";
    case FRAMESIZE_VGA:   return "vga";
    case FRAMESIZE_SVGA:  return "svga";
    case FRAMESIZE_XGA:   return "xga";
    default:              return "qvga";
  }
}

static framesize_t frameSizeFromName(const char* n) {
  if (!strcmp(n, "qqvga")) return FRAMESIZE_QQVGA;
  if (!strcmp(n, "qvga"))  return FRAMESIZE_QVGA;
  if (!strcmp(n, "cif"))   return FRAMESIZE_CIF;
  if (!strcmp(n, "vga"))   return FRAMESIZE_VGA;
  if (!strcmp(n, "svga"))  return FRAMESIZE_SVGA;
  if (!strcmp(n, "xga"))   return FRAMESIZE_XGA;
  return FRAMESIZE_QVGA;
}

static String sliderRow(const char* label, const char* var, int mn, int mx, int val) {
  String s = "<div class='r'><label>";
  s += label;
  s += " <b id='v_"; s += var; s += "'>"; s += val; s += "</b></label>";
  s += "<input type='range' min='"; s += mn; s += "' max='"; s += mx;
  s += "' value='"; s += val; s += "' oninput=\"setv('"; s += var; s += "',this.value)\"></div>";
  return s;
}

static String checkRow(const char* label, const char* var, bool on) {
  String s = "<div class='r c'><label>";
  s += label;
  s += "</label><input type='checkbox' ";
  if (on) s += "checked ";
  s += "onchange=\"setv('"; s += var; s += "',this.checked?1:0)\"></div>";
  return s;
}

// ---------- Pagina principal ----------
static esp_err_t index_handler(httpd_req_t *req) {
  sensor_t *s = esp_camera_sensor_get();
  const char* cur = frameSizeName(s->status.framesize);

  String html =
    "<!DOCTYPE html><html><head><meta charset='utf-8'>"
    "<meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<title>ESP32-CAM</title><style>"
    "body{font-family:sans-serif;background:#111;color:#eee;margin:0;padding:12px}"
    "h2{text-align:center;margin:6px 0 12px}"
    "img{width:100%;max-width:720px;display:block;margin:0 auto 12px;border-radius:8px;border:2px solid #444;background:#000}"
    ".p{max-width:720px;margin:0 auto;background:#1c1c1c;border-radius:8px;padding:10px 14px}"
    ".r{display:flex;flex-direction:column;margin:8px 0}"
    ".r.c{flex-direction:row;justify-content:space-between;align-items:center}"
    "label{font-size:14px;margin-bottom:2px}input[type=range]{width:100%}"
    "select,button{padding:6px 10px;border-radius:6px;border:1px solid #555;background:#2a2a2a;color:#eee}"
    "input[type=checkbox]{width:22px;height:22px}"
    "</style></head><body><h2>ESP32-CAM en vivo</h2>"
    "<img id='v' src=''>"
    "<div class='p'>"
    "<div class='r'><label>Resolucion</label><select onchange=\"setv('framesize',this.value)\">";

  const char* names[]  = {"qqvga", "qvga", "cif", "vga", "svga", "xga"};
  const char* labels[] = {"QQVGA 160x120", "QVGA 320x240", "CIF 400x296",
                          "VGA 640x480", "SVGA 800x600", "XGA 1024x768"};
  for (int i = 0; i < 6; i++) {
    html += "<option value='"; html += names[i]; html += "'";
    if (!strcmp(names[i], cur)) html += " selected";
    html += ">"; html += labels[i]; html += "</option>";
  }
  html += "</select></div>";

  html += sliderRow("Calidad JPEG (menor = mejor calidad, mas pesado)", "quality", 4, 63, s->status.quality);
  html += sliderRow("Brillo", "brightness", -2, 2, s->status.brightness);
  html += sliderRow("Contraste", "contrast", -2, 2, s->status.contrast);
  html += sliderRow("Saturacion", "saturation", -2, 2, s->status.saturation);
  html += sliderRow("Nivel de exposicion (AE)", "ae_level", -2, 2, s->status.ae_level);
  html += checkRow("Espejo horizontal", "hmirror", s->status.hmirror);
  html += checkRow("Voltear vertical", "vflip", s->status.vflip);
  html += checkRow("Balance de blancos auto", "awb", s->status.awb);
  html += checkRow("Exposicion auto", "aec", s->status.aec);
  html += checkRow("Ganancia auto", "agc", s->status.agc);
  html += checkRow("Flash LED", "flash", digitalRead(FLASH_LED_PIN));

  html +=
    "</div>"
    "<script>"
    "document.getElementById('v').src='http://'+location.hostname+':81/stream';"
    "function setv(k,v){"
    " var e=document.getElementById('v_'+k); if(e) e.textContent=v;"
    " fetch('/control?var='+k+'&val='+v).catch(function(){});"
    "}"
    "</script></body></html>";

  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, html.c_str(), html.length());
}

// ---------- Control de parametros ----------
static esp_err_t control_handler(httpd_req_t *req) {
  char query[128];
  char var[32], val[32];

  if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK ||
      httpd_query_key_value(query, "var", var, sizeof(var)) != ESP_OK ||
      httpd_query_key_value(query, "val", val, sizeof(val)) != ESP_OK) {
    httpd_resp_send_404(req);
    return ESP_FAIL;
  }

  sensor_t *s = esp_camera_sensor_get();
  int v = atoi(val);
  int res = 0;

  if      (!strcmp(var, "framesize"))  res = s->set_framesize(s, frameSizeFromName(val));
  else if (!strcmp(var, "quality"))    res = s->set_quality(s, v);
  else if (!strcmp(var, "brightness")) res = s->set_brightness(s, v);
  else if (!strcmp(var, "contrast"))   res = s->set_contrast(s, v);
  else if (!strcmp(var, "saturation")) res = s->set_saturation(s, v);
  else if (!strcmp(var, "ae_level"))   res = s->set_ae_level(s, v);
  else if (!strcmp(var, "hmirror"))    res = s->set_hmirror(s, v);
  else if (!strcmp(var, "vflip"))      res = s->set_vflip(s, v);
  else if (!strcmp(var, "awb"))        res = s->set_whitebal(s, v);
  else if (!strcmp(var, "aec"))        res = s->set_exposure_ctrl(s, v);
  else if (!strcmp(var, "agc"))        res = s->set_gain_ctrl(s, v);
  else if (!strcmp(var, "flash"))      digitalWrite(FLASH_LED_PIN, v ? HIGH : LOW);
  else res = -1;

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, res == 0 ? "OK" : "ERR", HTTPD_RESP_USE_STRLEN);
}

// ---------- Stream MJPEG ----------
static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = ESP_OK;
  char part_buf[64];

  res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("Error al capturar imagen");
      res = ESP_FAIL;
    } else {
      size_t hlen = snprintf(part_buf, sizeof(part_buf), STREAM_PART, (unsigned)fb->len);
      res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
      if (res == ESP_OK) res = httpd_resp_send_chunk(req, part_buf, hlen);
      if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
      esp_camera_fb_return(fb);
    }
    if (res != ESP_OK) break;  // el cliente cerro la conexion
  }
  return res;
}

void startServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;

  httpd_uri_t index_uri;
  memset(&index_uri, 0, sizeof(index_uri));
  index_uri.uri = "/"; index_uri.method = HTTP_GET; index_uri.handler = index_handler;

  httpd_uri_t control_uri;
  memset(&control_uri, 0, sizeof(control_uri));
  control_uri.uri = "/control"; control_uri.method = HTTP_GET; control_uri.handler = control_handler;

  httpd_uri_t stream_uri;
  memset(&stream_uri, 0, sizeof(stream_uri));
  stream_uri.uri = "/stream"; stream_uri.method = HTTP_GET; stream_uri.handler = stream_handler;

  if (httpd_start(&index_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(index_httpd, &index_uri);
    httpd_register_uri_handler(index_httpd, &control_uri);
    httpd_register_uri_handler(index_httpd, &stream_uri);  // Soporte directo en puerto 80
  }
  config.server_port += 1;       // puerto 81 (dedicado de video para cero bloqueo)
  config.ctrl_port   += 1;
  if (httpd_start(&stream_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);  // Soporte dedicado en puerto 81
  }
}

void setup() {
  // Desactiva el detector de brownout. Si sospechas problemas de
  // alimentacion, comenta esta linea para ver los avisos en el Serial.
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  Serial.begin(115200);
  Serial.setDebugOutput(false);

  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(FLASH_LED_PIN, LOW);

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk  = XCLK_GPIO_NUM;
  config.pin_pclk  = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href  = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn  = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.grab_mode    = CAMERA_GRAB_LATEST;

  if (psramFound()) {
    config.frame_size   = FRAMESIZE_QVGA;
    config.jpeg_quality = 15;
    config.fb_count     = 2;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
  } else {
    config.frame_size   = FRAMESIZE_QVGA;
    config.jpeg_quality = 15;
    config.fb_count     = 1;
    config.fb_location  = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Fallo al iniciar la camara: 0x%x. Reiniciando...\n", err);
    delay(2000);
    ESP.restart();
  }

  // Crear la red WiFi propia
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASSWORD, AP_CHANNEL, 0, 4);
  WiFi.setSleep(false);

  startServer();

  Serial.println();
  Serial.print("Red WiFi creada: ");
  Serial.println(AP_SSID);
  Serial.print("Abre en tu navegador: http://");
  Serial.println(WiFi.softAPIP());
}

void loop() {
  delay(10000);
}
