# Design

## Context

Motivasyon için proposal.md → Why bölümüne bak. Bugünkü durum:

- `tracker_thread.EyeTrackerThread.run` her kare için şunları yapar: MediaPipe → `extract_gaze_observation` (7B `features`) → `GazeCalibrator.predict` → smoother → overlay.
- `neural_gaze.NeuralGazeEstimator` hazır ama hiçbir yerden çağrılmıyor. İçinde landmark'lardan yumuşatılmış yüz kutusu çıkaran `compute_face_bbox` ve BGR kırpıntıdan yaw/pitch (radyan) veren `estimate_from_crop_bgr` var.
- `GazeCalibrator` (gaze_model.py) 7B özellikleri normalize eder. X ve Y için ayrı ridge modeli kurar:
  - X tabanı: `[1, iris_x, blend_x, head_yaw, iris_x²]`
  - Y tabanı: `[1, iris_y, lid_y, blend_y, head_pitch, iris_y²]`
  - Ceza vektöründe kesişime 0, son (kuadratik) terime 4 uygulanır.
  - Kayıt `version: 6` JSON'dur ve yüklemede boyutlar katı biçimde doğrulanır.
- Kalibrasyon penceresi `observation_ready` sinyalinden `obs.features` toplar ve `add_target_samples` ile verir.
- Bu makine KDE Plasma Wayland'da çalışıyor. xdg-desktop-portal 1.22.2 kurulu ve `org.freedesktop.portal.GlobalShortcuts` v2 ile `org.freedesktop.host.portal.Registry` v1 arayüzlerini sunuyor (2026-12-20'de gözlendi).

## Goals / Non-Goals

**Goals:**
- Hem AI hem iris için tek bir `GazeCalibrator` API'si (`predict(features, head_gain)`) olsun. Model seçimi girdinin boyutundan çıkar.
- GPU sağlayıcısı, ısınma ve geri düşme mantığı tek yerde (`neural_gaze`) dursun. Takip iş parçacığı yalnızca "AI açık mı, yaw/pitch ne" bilgisini görsün.
- Platforma özgü kod modüllere ayrılsın. Windows modülleri Linux'ta, Linux modülleri Windows'ta içe aktarılmasın.

**Non-Goals:**
- ResNet çıkarımını ayrı bir iş parçacığına ya da kuyruğa taşımak.
- Kısayolları kullanıcının arayüzden değiştirmesi (portal kendi ayar ekranını sunar).
- Kalibrasyon kalitesi eşiklerini değiştirmek.

## Decisions

### D1 — Sağlayıcı seçimi ve ısınma (`neural_gaze`)
- **Tercih sırası:**
  - Windows: `DmlExecutionProvider`, `CPUExecutionProvider`.
  - Linux: `WebGpuExecutionProvider`, `CPUExecutionProvider`.
  - Diğer platformlar: yalnızca `CPUExecutionProvider`.
- **Oturum seçenekleri:** DirectML için bugünkü ayarlar (`enable_mem_pattern=False`, `ORT_SEQUENTIAL`) yalnızca DirectML'de uygulanır. WebGPU'da varsayılanlar kullanılır.
- **Oturum açılamazsa:** Oturum yalnızca CPU ile yeniden açılır.
- **Isınma:** Oturum açıldıktan sonra 448×448'lik rastgele bir blob ile 3 ısınma ve 10 ölçüm çalıştırılır.
  - `ai_enabled = (aktif sağlayıcı GPU) and (medyan ≤ 25 ms)`.
  - Sonuç `backend_label` (ör. `GPU (WebGPU)`) ve `disabled_reason` (`no_gpu` | `slow` | `error` | None) olarak açığa çıkar.
- **Çalışırken hata:** Çıkarım istisna fırlatırsa `ai_enabled = False` ve `disabled_reason = "error"` yapılır, tahmin `None` döner. Tahmin metodu istisnayı yutar.
- **Neden:** Kullanıcı, CPU'lu ve eski kartlı makinelerde davranışın bugünküyle aynı kalmasını istedi. CPU'da 56 ms süren bir çıkarım 30 FPS'i yarıya indirirdi.
- **Reddedilen:** CPU'da her N karede bir çalıştırmak. Ek karmaşıklık getirir ve kazancı belirsiz.

### D2 — Gözlem ve özellik düzeni
- `GazeObservation`'a `neural: Optional[np.ndarray]` (shape (2,): `[nn_yaw, nn_pitch]`, radyan) eklenir. `features` 7B olarak kalır.
- Takip iş parçacığı, AI açıksa landmark'lardan yüz kutusunu alır, aynalanmış BGR kareden keser ve `neural`'ı doldurur.
- `GazeObservation.model_features()` iki biçim döner:
  - `neural` varsa 9B `[*features, nn_yaw, nn_pitch]`;
  - yoksa 7B `features`.
- Kalibrasyon penceresi ve `predict` çağrısı bu metodu kullanır.
- **Neden:** Mevcut 7B indeksleri ve testler bozulmaz. Model seçimi girdinin boyutundan çıkar.

### D3 — Çift model kalibrasyonu (`gaze_model`)
- İç yapı: `_RidgeModel` (mean, std, weights_x, weights_y, bias_offset, cv_rmse). `GazeCalibrator` iki alan tutar: `iris` (her zaman) ve `fused` (isteğe bağlı).
- **Birleşik model tabanları:** Mevcut sıra korunur, ResNet değeri baş açısından hemen sonra eklenir, kuadratik terim yine sonda kalır (`_solve_ridge_1d` son terime ekstra ceza uygular).
  - X: `[1, iris_x, blend_x, head_yaw, nn_yaw, iris_x²]` (6)
  - Y: `[1, iris_y, lid_y, blend_y, head_pitch, nn_pitch, iris_y²]` (7)
- **`head_gain`:** Yalnızca `head_yaw` ve `head_pitch`'e uygulanır, `nn_*` değerlerine uygulanmaz.
- **`add_target_samples`:** 7B ve 9B örnekleri kabul eder.
- **`fit()`:**
  - İris modeli her zaman tüm örneklerin ilk 7 sütunuyla eğitilir.
  - Birleşik model yalnızca her hedef noktada en az 4 adet 9B örnek varsa, o örneklerle eğitilir.
  - Ortak LOPO-CV ve alpha ızgarası iki modele de uygulanır.
  - `CalibrationSummary` iki modelin RMSE değerini taşır. Kalite etiketi, kullanılacak modelin RMSE'sinden hesaplanır.
- **`predict(features)`:**
  - `len == 9` ve `fused` varsa birleşik model kullanılır.
  - Aksi halde ilk 7 sütunla iris modeli kullanılır.
- **`recenter_to_center`:** O an kullanılan modelin `bias_offset` değerini ayarlar. Her modelin kendi `bias_offset`'i vardır.
- **`is_calibrated`:** İris modelinin geçerliliğine bakar. `has_fused` ayrı bir özelliktir.
- **Reddedilen:** Birleşik modelde iris+AI özellikleri ve tüm etkileşim terimleri. Kalibrasyon başına ~13 noktada aşırı öğrenir.

### D4 — Dosya biçimi v7 ve v6 uyumluluğu
- **v7 biçimi:**
  ```json
  {"version": 7,
   "iris":  {"mean", "std", "weights_x", "weights_y", "bias_offset"},
   "fused": {"mean", "std", "weights_x", "weights_y", "bias_offset"} | null,
   "summary": {...}}
  ```
  Boyutlar katı biçimde doğrulanır: iris 7/5/6, birleşik 9/6/7. Birleşik bölüm bozuksa yalnızca o bölüm atılır ve iris modeli yüklenir.
- **v6:** Bugünkü kökteki alanlar `iris` modeli olarak okunur, `fused = None` olur.
- **Diğer sürümler** reddedilir.
- **Kayıt:** Yalnızca `fit()` ya da recenter sonrası yazılır. Yükleme sırasında bir v6 dosyası v7'ye çevrilip yazılmaz (spec: "dosya değiştirilmez").
- **Arayüz:** `MainWindow`, AI açık ve `not has_fused` iken kalibrasyon durum alanında "AI için yeniden kalibre et" önerisini gösterir.

### D5 — Kamera (`tracker_thread`)
- `_camera_attempts(target_width)` platforma göre deneme listesini döner:
  - Windows: bugünkü liste (DSHOW+MJPG, DSHOW, MSMF, ANY).
  - Linux: `[(CAP_V4L2, w>=1280), (CAP_V4L2, False), (CAP_ANY, False)]`.
- `enumerate_cameras` aynı birincil backend'i kullanır.

### D6 — Linux pencere ve overlay
- `main.main()`, `QApplication` oluşturulmadan önce `sys.platform.startswith("linux")` ise `os.environ.setdefault("QT_QPA_PLATFORM", "xcb")` çalıştırır.
- Overlay'in Qt bayraklarına (`WindowStaysOnTopHint | Tool | WindowTransparentForInput | WindowDoesNotAcceptFocus`) Linux'ta `X11BypassWindowManagerHint` eklenir.
  - Uygulama sırasında değişti, sebebi: KWin ekran boyutundaki pencereyi panel dışındaki alana maximize ediyor ve overlay 34 px kayıyordu (2026-12-22'de ölçüldü).
- Kalibrasyon penceresi xcb'de önce küçük açılır, hedef ekrana taşınır, sonra tam ekran yapılır; sonuç kontrol edilir ve gerekirse tekrarlanır.
  - Uygulama sırasında değişti, sebebi: KWin yeni pencereyi etkin monitörde açıp orada tam ekran yapıyordu (2026-12-22'de gözlendi). Burada bypass kullanılmaz, çünkü ESC için klavye odağı gerekiyor.
- Win32 çağrıları zaten `_is_windows()` kontrolüyle korunuyor.
- `overlay_window`, `win32_overlay`'i bugünkü gibi içe aktarmaya devam eder. Modülün en üstünde Windows'a özgü bir içe aktarma yok: `ctypes.wintypes` Linux'ta da içe aktarılabiliyor, bu yüzden dokunulmaz.
- `ctypes.windll` erişimleri `_is_windows()` kontrolünün arkasında kalır.
- **Reddedilen:** Wayland'a özgü layer-shell. PyQt6'da LayerShellQt bağlaması yok.

### D7 — Linux kısayolları (`ui/portal_hotkeys.py`)
- Sınıf: `PortalHotkeyManager(QObject)`. Arayüzü `GlobalHotkeyManager`'a benzer: `register_all(callbacks)`, `unregister_all()` ve `status_changed(str)` sinyali.
- **D-Bus kütüphanesi:** `jeepney` (yalnızca Linux bağımlılığı); bir worker iş parçacığında engelleyici bağlantı kullanılır ve tetiklenen kısayollar ana Qt iş parçacığına sinyalle taşınır.
  - Uygulama sırasında değişti, sebebi: PyQt6.QtDBus `a(sa{sv})` dizisini marshal edemiyor; süreç libdbus "expected type array" hatasıyla çöküyor ya da yapı tipi kayıtlı değil diyor (2026-12-20'de denendi).
- **Akış:**
  1. `~/.local/share/applications/io.github.eyetracker.Overlay.desktop` dosyası yazılır ya da güncellenir (Exec → `baslat.sh`, donmuş derlemede çalıştırılabilir dosya).
  2. `org.freedesktop.host.portal.Registry.Register("io.github.eyetracker.Overlay", {})` çağrılır.
  3. `CreateSession` çağrılır.
  4. `BindShortcuts` çağrılır; önerilen tetikleyiciler `CTRL+SHIFT+e/c/p/r`.
  5. `Activated` sinyali gelince geri çağrı çalıştırılır.
  - Uygulama sırasında değişti, sebebi: Registry, `.desktop` dosyası olmadan "App info not found" hatası veriyor. Bu durumda portal, kısayolları süreci başlatan uygulamanın (terminal, IDE) bölümüne yazıyor (2026-12-20'de gözlendi). Dosya ayrıca uygulamayı masaüstü menüsüne ekler.
- Hata, red ya da portal olmaması durumunda `status_changed` sinyali Türkçe bir mesaj taşır ve uygulama çalışmaya devam eder.
- `MainWindow._setup_hotkeys`, Windows'ta `GlobalHotkeyManager`'ı, Linux'ta `PortalHotkeyManager`'ı içe aktarır. Eylem geri çağrıları ortaktır.
- **Reddedilenler:** KGlobalAccel (yalnızca KDE'de var); X11 `XGrabKey` (XWayland'da yalnızca pencere odaktayken çalışır).

### D8 — Bağımlılıklar
`pyproject.toml`:

```toml
"onnxruntime-directml>=1.18.0; sys_platform == 'win32'",
"onnxruntime-webgpu>=1.27.0; sys_platform == 'linux'",
"jeepney>=0.8.0; sys_platform == 'linux'",
```

`uv.lock` yeniden üretilir ve repoya eklenir. Bugün izlenmiyor; bu değişiklikle izlenmeye başlar.

## Risks / Trade-offs

- **[Risk]** KWin, XWayland'daki keep-above penceresini tam ekran bir uygulamanın altına koyabilir. → Overlay yayın için ekran paylaşımında görünür kalır. Prove aşamasında gözlenir; sorun çıkarsa layer-shell `[later]` olarak kayıtlı.
- **[Risk]** KDE portalı, Registry'siz host uygulamalarda kimliği boş görüp bağlamayı reddedebilir. → D7'de Registry çağrısı var. Yine reddedilirse spec gereği kısayollar kapalı kalır ve durum mesajı gösterilir.
- **[Risk]** `onnxruntime-webgpu` ilk çıkarımda shader derlediği için ~120 ms sürer. → Isınma, takip başlamadan önce yükleme durumunda yapılır.
- **[Risk]** ResNet'in kare başına eklediği ~15 ms, yavaş CPU'larda MediaPipe ile birlikte 33 ms'yi aşabilir. → Isınma eşiği yalnızca ResNet'i ölçüyor. FPS etiketi bunu görünür kılar; eşik ileride FPS'e bağlanabilir.
- **[Trade-off]** Birleşik model yalnızca AI açıkken toplanan örneklerle eğitilir. Kalibrasyon sırasında AI kapanırsa birleşik model eğitilmez ve kullanıcı yeniden kalibre etmelidir.

## Migration Plan

- v6 dosyası okunur ve dokunulmaz. İlk yeni kalibrasyonda v7 yazılır.
- Geri dönüş: Eski sürüm v7 dosyasını reddedip kalibrasyonsuz açılır. Kullanıcı yeniden kalibre ederek ya da `data/calibration.json` dosyasını silerek devam eder. README'de bir cümleyle belirtilir.
