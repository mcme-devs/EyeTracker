# Proposal

## Why

Uygulama yalnızca Windows'ta çalışıyor. Overlay ve kısayollar Win32 üzerinden yazılmış, kamera DirectShow/MSMF ile açılıyor ve `onnxruntime-directml` paketinin Linux sürümü yok. Ayrıca GPU'da çalışan ResNet34 bakış modeli (`NeuralGazeEstimator`) yazılmış ama hiçbir yerden çağrılmıyor; takip tamamen CPU'daki MediaPipe iris ve baş açısıyla yapılıyor. Bu yüzden ekran kartı ne Windows'ta ne Linux'ta kullanılıyor. Amaç uygulamayı Linux'ta (KDE Wayland, AMD RX 6650 XT) çalışır hale getirmek ve kartı takipte gerçekten kullanmak. Bunu yaparken eski kartlarda ve Windows'ta bugün çalışan yol bozulmamalı.

## What Changes

- ResNet34 bakış modeli takip hattına bağlanır. Model GPU'da çalışır: Linux'ta WebGPU (Vulkan), Windows'ta DirectML. GPU yoksa, model yavaşsa ya da hata verirse uygulama yalnızca iris takibine düşer. Bu durumda davranış bugünküyle aynıdır.
- Kalibrasyon aynı örneklerden iki model eğitir: yalnızca iris (7B, bugünkü model) ve iris+AI (9B, modelin yaw/pitch çıktısı iki ek özellik olarak). Kalibrasyon dosyasının biçimi `version: 7` olur. Eski `version: 6` dosyaları iris modeli olarak yüklenmeye devam eder.
- Linux'ta kamera V4L2 ile açılır. Overlay XWayland (`xcb`) altında her zaman üstte ve tıklama geçirgen çalışır. Global kısayollar xdg-desktop-portal GlobalShortcuts üzerinden kaydedilir.
- Bağımlılıklar platforma göre ayrılır: Windows'ta `onnxruntime-directml`, Linux'ta `onnxruntime-webgpu`. Linux için `baslat.sh` başlatıcısı ve README'ye bir Linux bölümü eklenir.
- **BREAKING** (yalnızca biçim): Yeni kaydedilen kalibrasyon dosyaları v7 olur. Uygulamanın eski sürümü v7 dosyasını okuyamaz ve kalibrasyonsuz açılır.

### Decisions (kullanıcının)

- **Kartın aktif kullanımı:** ResNet34 takibe bağlanır. Reddedilenler: yalnızca altyapıyı hazırlamak (kart yine kullanılmazdı), MediaPipe GPU delegate (CPU zaten hızlı, Windows'ta bu seçenek yok).
- **Birleştirme:** Modelin yaw/pitch çıktısı ayrı bir özellik olarak eklenir ve tek kalibrasyon iki model eğitir. Eski v6 dosyası iris modeli olarak çalışır; arayüz AI için bir kez yeniden kalibrasyon önerir. Reddedilenler: kaynak seçilen ayrı İris/AI modları, tahminleri elle ayarlanan ağırlıkla harmanlamak.
- **Linux'ta kısayollar:** xdg-desktop-portal GlobalShortcuts, Windows'takiyle aynı varsayılan tuşlarla (Ctrl+Shift+E/C/P/R). Reddedilenler: Linux'ta kısayol olmaması, komut satırı + elle KDE ayarı.

### Ajanın kararları

- **Linux çıkarım backend'i:** `onnxruntime-webgpu`. Spike ölçümü (2026-12-20, RX 6650 XT): ResNet34 448×448 girdiyle medyan 15.6 ms; CPU'da 56.5 ms; çıktı CPU ile aynı (en büyük fark 5e-6); çalışırken GPU %70 dolu. Reddedilenler: `onnxruntime-rocm` ve `onnxruntime-migraphx`. İkisi de `libMIOpen.so.1` / `libmigraphx_c.so.3` gibi sistem kütüphaneleri ve belirli bir ROCm sürümü istiyor; bu makinede yüklenemediler.
- **AI'ın açılma koşulu:** Aktif sağlayıcı bir GPU sağlayıcısı olmalı ve ısınma ölçümünde medyan ≤ 25 ms çıkmalı. Aksi halde yalnızca iris kullanılır. Böylece CPU'lu ya da çok eski kartlı makinelerde FPS düşmez.
- **Çalışırken hata:** Çıkarım hata verirse AI o oturum boyunca kapanır ve iris takibi devam eder.
- **Linux kamera:** `cv2.CAP_V4L2` (önce MJPG), ardından `CAP_ANY`.
- **Linux pencere sistemi:** Uygulama Linux'ta `QT_QPA_PLATFORM=xcb` ile açılır. Kullanıcı bu değişkeni kendisi verdiyse ona dokunulmaz. Sebep: Qt, Wayland'da pencereyi her zaman üstte tutamıyor.
- **Çıkarımın yeri:** ResNet çıkarımı takip iş parçacığında MediaPipe'tan sonra sırayla çalışır, ayrı bir worker açılmaz. Kare başına 15 ms ile 30 FPS bütçesine sığıyor.

### Varsayımlar (doğrulanmadı)

- "Eski kartlar" derken Windows'taki DirectML yolu (ör. GTX 1070) kastediliyor. WebGPU, Linux'ta da Vulkan destekleyen eski kartları kapsar.
- KWin, XWayland penceresinde keep-above ve tıklama geçirgenliğini uyguluyor. Overlay'in tam ekran bir uygulamanın üstünde kalıp kalmadığı prove aşamasında gözlenecek.
- KDE'deki xdg-desktop-portal GlobalShortcuts arayüzünü sunuyor.

### Kapsam dışı

- macOS desteği.
- MediaPipe GPU delegate.
- ROCm/MIGraphX çıkarım yolu.
- Wayland'a özgü (layer-shell) overlay.

**Build skills:** `tdd` · `migration`

## Capabilities

### New Capabilities

- `gaze-inference`: Bakış modelinin hangi donanımda çalışacağının seçimi, AI sinyalinin açılıp kapanması, iris takibine geri düşme ve aktif backend'in gösterimi.
- `gaze-calibration`: Kalibrasyonun yalnızca iris ve iris+AI modellerini eğitmesi, hangi modelin kullanılacağı ve kalibrasyon dosyasının biçimi (v6 uyumluluğu dahil).
- `desktop-integration`: Her işletim sisteminde kameranın açılması, overlay penceresinin davranışı, global kısayollar ve başlatma.

### Modified Capabilities

(yok — `openspec/specs/` boş)

## Impact

- **Kod:** `src/eye_tracker/neural_gaze.py`, `gaze_model.py`, `tracker_thread.py`, `main.py`, `ui/main_window.py`, `ui/overlay_window.py`; yeni Linux kısayol modülü (`ui/portal_hotkeys.py`); `ui/win32_overlay.py` yerinde kalır.
- **Bağımlılıklar:** `pyproject.toml`'da platforma göre ayrılan onnxruntime paketleri; `uv.lock` yeniden üretilir.
- **Veri:** `data/calibration.json` v7 olarak yazılır, v6 okunmaya devam eder.
- **Dosyalar:** `baslat.sh` ve README güncellenir. Testler `tests/` altına eklenir.
