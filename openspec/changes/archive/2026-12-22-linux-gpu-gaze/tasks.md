# Tasks — linux-gpu-gaze

**Tier:** standard
**Execution:** native (görevler `gaze_model.py`, `tracker_thread.py` ve `main_window.py` dosyalarını paylaşıyor)

Tasarım kararları için design.md D1–D8'e bak. Testler `tests/` altına yazılır ve `.venv/bin/python -m pytest` ile çalışır. Qt testleri Linux'ta `QT_QPA_PLATFORM=offscreen` ile çalışır.

## 1. Kurulum ve başlatma

- [x] 1.1 `pyproject.toml`'da onnxruntime bağımlılığını platforma göre ayır (D8), `uv lock` ile `uv.lock`'u yeniden üret ve `uv sync --extra dev` çalıştır. Doğrulama: `.venv/bin/python -c "import onnxruntime as o; print(o.get_available_providers())"` çıktısında `WebGpuExecutionProvider` görünmeli → Linux'ta temiz kurulum · model: haiku
- [x] 1.2 `baslat.sh` ekle (çalıştırılabilir; `.venv/bin/python run.py`, proje dizinine `cd`) ve README'ye Linux kurulum/başlatma bölümünü ekle (uv, V4L2 grubu `video`, KDE kısayol onayı, v7 kalibrasyon notu). Doğrulama: `./baslat.sh` uygulamayı açar → Linux başlatıcı · model: haiku

## 2. Kamera

- [x] 2.1 `tracker_thread`'e platforma göre `_camera_attempts(target_width)` ekle; `_open_camera` ve `enumerate_cameras` bunu kullansın (D5). Test: `sys.platform` monkeypatch ile Windows listesi bugünküyle aynı, Linux listesi V4L2+MJPG / V4L2 / ANY olmalı. Doğrulama: `/dev/video0` ile takip açılır → Linux webcam, Linux'ta kamera listesi, Windows davranışı değişmez · model: haiku

## 3. Linux pencere sistemi

- [x] 3.1 `main.main()` içinde Linux'ta `QApplication`'dan önce `os.environ.setdefault("QT_QPA_PLATFORM", "xcb")` çağır (D6). Mantığı test edilebilir küçük bir fonksiyona ayır ve iki durumu test et: değişken boş → `xcb`; `wayland` → değişmez → KDE Wayland oturumu, Kullanıcı platformu kendisi seçtiyse · model: haiku

## 4. Çıkarım backend'i

- [x] 4.1 `NeuralGazeEstimator`'a şunları ekle: platforma göre sağlayıcı tercih sırası, oturum açılamazsa CPU ile yeniden açma, ısınma ölçümü (3 ısınma + 10 ölçüm, medyan ≤ 25 ms), `ai_enabled`, `disabled_reason` ve `backend_label` (D1). DirectML'e özgü oturum ayarlarını yalnızca DirectML'de uygula. Testleri sahte bir `ort` oturumuyla yaz (sağlayıcı listesi, gecikme ve hata enjekte edilebilir): Linux→WebGPU, Windows→DML, GPU yok→CPU ve AI kapalı, yavaş→AI kapalı, hızlı→AI açık. Ayrıca makinede gerçek modelle bir kez çalıştırıp `GPU (WebGPU)` ve `ai_enabled=True` sonucunu gözle → Linux'ta AMD kart, Windows'ta DirectML kartı, GPU sağlayıcısı yok, Hızlı GPU, Yalnızca CPU, Yavaş GPU · model: sonnet
- [x] 4.2 Çıkarım metodu istisnayı yutsun: `ai_enabled=False`, `disabled_reason="error"`, dönüş `None`. Testte sahte oturum `run` sırasında istisna fırlatır; sonraki çağrılar oturuma gitmeden `None` döner → Sürücü hatası · model: haiku

## 5. Çift model kalibrasyonu

- [x] 5.1 `gaze_model.py`'ye **dokunmadan önce** bugünkü kodla altın bir test verisi üret: sabit tohumlu sentetik 13 noktalı örneklerle `fit()` çalıştırıp `save()` ile `tests/fixtures/calibration_v6.json` dosyasını yaz. Birkaç özellik vektörü için `predict` çıktılarını `tests/fixtures/calibration_v6_expected.json` dosyasına yaz. Fixture'ları üreten betiği `tests/fixtures/README.md`'de bir satırla belirt. Doğrulama: iki dosya repoda olmalı → Eski dosya ile açılış (ön koşul) · model: haiku
- [x] 5.2 `GazeObservation.neural` ve `model_features()` ekle (D2). `GazeCalibrator`'ı iç `_RidgeModel` ile iris ve isteğe bağlı birleşik model olacak şekilde yeniden düzenle (D3): 7B/9B örnek kabulü, çift `fit()`, boyuta göre `predict` seçimi, model başına `bias_offset` ve iki RMSE taşıyan `CalibrationSummary`. Testler: 9B örneklerle `fit` sonrası `has_fused`; 7B örneklerle `has_fused=False`; birleşik model varken 7B girdi iris modeline gider; mevcut gaze testleri geçer → AI açıkken kalibrasyon, AI kapalıyken kalibrasyon, AI ile kalibre edilip GPU'suz açılış, Oturum içinde AI kapanırsa · model: sonnet
- [x] 5.3 v7 `save` ve v7/v6 `load` yaz (D4). Testler: v7 kaydet→yükle sonrası tahminler aynı; `calibration_v6.json` yüklenir, tahminleri `_expected` ile 1e-9 içinde eşleşir ve dosyanın bayt içeriği değişmez; boyutları bozuk dosya reddedilir; yalnızca `fused` bölümü bozuksa iris modeli yüklenir → Kaydetme, Bozuk dosya, Eski dosya ile açılış · model: sonnet

## 6. Takip hattı ve arayüz

- [x] 6.1 `EyeTrackerThread.run` içinde şunları yap: yükleme aşamasında `NeuralGazeEstimator`'ı oluştur (istisna olursa AI kapalı); AI açıksa her karede yüz kutusunu al, aynalanmış BGR kareden kes ve `obs.neural`'ı doldur; `predict(obs.model_features())` çağır; `backend_changed` ile `Iris + AI · GPU (WebGPU)` / `Iris · CPU` biçiminde etiket yay; çalışırken AI kapanırsa `status_changed` ile bildir ve etiketi güncelle. Kalibrasyon penceresi `obs.model_features()` toplasın. Test: sahte estimator ile bir kare işleme yolu → `neural` dolu ve 9B tahmin; estimator hata verince 7B tahmin ve tek bir durum mesajı → Hızlı GPU, Sürücü hatası, AI ile kalibre edilip GPU'suz açılış, Oturum içinde AI kapanırsa · model: sonnet
- [x] 6.2 `MainWindow`'da backend etiketi yeni metni göstersin. AI açık ve `not has_fused` iken kalibrasyon alanında "AI için yeniden kalibre et" önerisi görünsün. Kalibrasyon özeti iki modelin RMSE değerini göstersin. Test: offscreen Qt'de üç durum (AI açık+fused, AI açık+yalnızca iris, AI kapalı) için etiket ve öneri metinleri → AI açık, AI kapalı, Eski dosya ve AI açık, AI açıkken kalibrasyon · model: sonnet

## 7. Global kısayollar

- [x] 7.1 `ui/portal_hotkeys.py` içinde `PortalHotkeyManager`'ı yaz (D7): Registry.Register, CreateSession, BindShortcuts (önerilen tetikleyiciler CTRL+SHIFT+E/C/P/R), Activated→geri çağrı, hata ya da redde `status_changed`. `MainWindow._setup_hotkeys` platforma göre yöneticiyi seçsin, eylem geri çağrıları ortak olsun. Test: oturum veri yolu olmayan bir ortamda (`DBUS_SESSION_BUS_ADDRESS` geçersiz) yönetici çökmeden `status_changed` yayar. Bu makinede elle doğrula: KDE onay penceresi çıkar, onaydan sonra başka bir uygulama öndeyken Ctrl+Shift+E overlay'i açıp kapatır → İlk açılış, Portal yok ya da reddedildi · model: sonnet
- [x] 7.2 Platform ayrımını test et: Linux'ta `main_window` içe aktarılınca `ctypes.windll`'e erişilmez ve Windows yöneticisi kaydedilmez; Windows'ta `portal_hotkeys` içe aktarılmaz (içe aktarma `MainWindow._setup_hotkeys` içinde, platform dalında yapılır). Mevcut `test_win32_overlay_click_through_topmost_and_hotkey_filter` geçer. Windows'ta gerçek çalıştırma bu makinede yapılamaz; prove'a "Windows'ta doğrulanmadı" diye not edilir → Windows'ta kısayol · model: haiku

## 8. Uçtan uca kontrol

- [x] 8.1 Uygulamayı bu makinede `./baslat.sh` ile aç ve şunları gözle: kamera açılıyor, etiket `Iris + AI · GPU (WebGPU)` gösteriyor, FPS ~30, `gpu_busy_percent` çalışırken artıyor, overlay diğer pencerelerin üstünde ve tıklamaları geçiriyor. Bir kalibrasyon yap ve `data/calibration.json` dosyasında `version: 7` ile `fused` bölümünü gör. Tam ekran bir pencerenin üstünde overlay davranışını not et → KDE Wayland oturumu, Kaydetme, Linux webcam · model: sonnet
  - Sonuç (2026-12-22, KDE Wayland, RX 6650 XT, 2 monitör): etiket `Iris + AI · GPU (WebGPU)`, ortalama 30.0 FPS, ısınma medyanı 12.9 ms; overlay ekranın tamamını kaplıyor, tıklama alanı boş ve tam ekran bir Wayland penceresinin üstünde görünüyor; `toggle-overlay` kısayolu overlay'i açıp kapatıyor.
  - Kamera girdisi, V4L2 sanal kameraya verilen sabit bir test görüntüsüydü. v7 ve `fused` içeren gerçek kalibrasyon 2026-12-20 tarihli dosyada görüldü; bu turda insanla yeni kalibrasyon yapılmadı.
  - Düzeltilen iki hata: overlay'in panel kadar kayması, kalibrasyonun yanlış monitörde açılması.
  - Windows'ta doğrulanmadı.
