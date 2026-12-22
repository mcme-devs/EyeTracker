# desktop-integration Specification

## Purpose
Uygulamanın Windows ve Linux masaüstüyle buluştuğu noktaları tanımlar: kamera yakalama, her zaman üstte ve tıklama geçirgen overlay, global kısayollar, kurulum ve başlatma.

## Requirements

### Requirement: Platforma göre kamera açma
Sistem kamerayı Windows'ta DirectShow, ardından MSMF ile; Linux'ta V4L2 ile açmayı denemelidir (SHALL). İkisinde de 1280 genişlik ve üstü için önce MJPG denenmeli, sonunda `CAP_ANY` denenmelidir (SHALL).

#### Scenario: Linux webcam
- **WHEN** Linux'ta `/dev/video0` bağlıyken takip başlatılır
- **THEN** kamera V4L2 ile açılır, kareler gelir ve ana pencerede çözünürlük ile FPS görünür

#### Scenario: Linux'ta kamera listesi
- **WHEN** Linux'ta kamera seçici doldurulur
- **THEN** açılabilen V4L2 aygıtları "Kamera N" olarak listelenir

#### Scenario: Windows davranışı değişmez
- **WHEN** uygulama Windows'ta çalıştırılır
- **THEN** kamera bugünkü sırayla (DSHOW+MJPG, DSHOW, MSMF, ANY) açılır

### Requirement: Linux'ta overlay penceresi
Sistem Linux'ta Qt'yi, kullanıcı `QT_QPA_PLATFORM` değişkenini kendisi vermediyse `xcb` ile başlatmalıdır (SHALL). Overlay her zaman üstte, odak almayan ve fare tıklamalarını alttaki pencerelere geçiren bir pencere olarak görünmelidir (SHALL).

#### Scenario: KDE Wayland oturumu
- **WHEN** uygulama KDE Wayland oturumunda `QT_QPA_PLATFORM` verilmeden açılır
- **THEN** Qt `xcb` platformunu kullanır, overlay diğer pencerelerin üstünde görünür ve overlay alanındaki tıklamalar alttaki pencereye gider

#### Scenario: Panelli ekranda overlay konumu
- **WHEN** overlay, masaüstü panelinin bulunduğu bir ekranda gösterilir
- **THEN** overlay panel alanı dahil ekranın tamamını kaplar ve bakış noktası kaymaz

#### Scenario: Tam ekran uygulama
- **WHEN** aynı ekranda bir uygulama tam ekran çalışır
- **THEN** overlay o uygulamanın üstünde görünür

#### Scenario: Kullanıcı platformu kendisi seçtiyse
- **WHEN** `QT_QPA_PLATFORM=wayland` ayarlanmış halde uygulama açılır
- **THEN** değişken değiştirilmez ve uygulama açılır

### Requirement: Kalibrasyonun seçilen ekranda açılması
Kalibrasyon penceresi, hangi ekran etkin olursa olsun kullanıcının seçtiği ekranda tam ekran açılmalıdır (SHALL). Hedef noktalar pencere yerine oturmadan başlamamalıdır (MUST).

#### Scenario: Etkin olmayan monitörde kalibrasyon
- **WHEN** Linux'ta iki monitör varken etkin olmayan monitör seçilip kalibrasyon başlatılır
- **THEN** pencere seçilen monitörü tamamen kaplar ve ilk hedef ondan sonra başlar

### Requirement: Linux'ta global kısayollar
Sistem Linux'ta overlay aç/kapa, kalibrasyon, duraklat ve ortala kısayollarını xdg-desktop-portal GlobalShortcuts ile kaydetmelidir (SHALL). Önerilen tuşlar Windows'takilerle aynı olmalıdır: Ctrl+Shift+E/C/P/R. Kısayol tetiklenince Windows'takiyle aynı eylem çalışmalıdır (SHALL).

#### Scenario: İlk açılış
- **WHEN** uygulama KDE'de ilk kez açılır
- **THEN** masaüstü dört kısayol için onay ister ve onaydan sonra Ctrl+Shift+E başka bir uygulama öndeyken overlay'i açıp kapatır

#### Scenario: Portal yok ya da reddedildi
- **WHEN** GlobalShortcuts portalı yoktur ya da kullanıcı isteği reddeder
- **THEN** uygulama çökmeden çalışır, kısayollar kapalı kalır ve ana pencerede bunu belirten bir durum mesajı görünür

### Requirement: Windows yolunun korunması
Windows'ta overlay'in Win32 tıklama geçirgenliği ve üstte tutulması ile `RegisterHotKey` kısayolları bugünkü gibi çalışmalıdır (MUST). Linux'a özgü kod Windows'ta yüklenmemelidir (MUST).

#### Scenario: Windows'ta kısayol
- **WHEN** Windows'ta Ctrl+Shift+E'ye basılır
- **THEN** overlay, değişiklikten önceki gibi açılıp kapanır

### Requirement: Platforma göre kurulum ve başlatma
Proje Windows'ta `onnxruntime-directml`, Linux'ta `onnxruntime-webgpu` kurmalıdır (SHALL). Linux için `baslat.sh` başlatıcısı ve README'de Linux kurulum adımları bulunmalıdır (SHALL).

#### Scenario: Linux'ta temiz kurulum
- **WHEN** Linux'ta temiz bir ortamda `uv sync --extra dev` çalıştırılır
- **THEN** kurulum hatasız tamamlanır, `onnxruntime` içe aktarılabilir ve sağlayıcı listesinde `WebGpuExecutionProvider` bulunur

#### Scenario: Linux başlatıcı
- **WHEN** `./baslat.sh` çalıştırılır
- **THEN** uygulama proje sanal ortamındaki Python ile açılır
