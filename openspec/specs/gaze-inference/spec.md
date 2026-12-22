# gaze-inference Specification

## Purpose
Derin öğrenme bakış modelinin (ResNet34) mevcut ekran kartında çalışıp takibe katılmasını sağlar. GPU yoksa, yavaşsa ya da hata verirse uygulama yalnızca iris takibine güvenle düşer.

## Requirements

### Requirement: Platforma göre GPU sağlayıcısı seçimi
Sistem bakış modelini Windows'ta DirectML, Linux'ta WebGPU sağlayıcısıyla açmayı denemeli (SHALL). Bu sağlayıcı kullanılamıyorsa CPU sağlayıcısıyla açmalıdır (SHALL).

#### Scenario: Linux'ta AMD kart
- **WHEN** uygulama Linux'ta, Vulkan destekli bir GPU'su olan makinede başlatılır
- **THEN** bakış modeli WebGPU sağlayıcısıyla açılır ve aktif sağlayıcı GPU olarak bildirilir

#### Scenario: Windows'ta DirectML kartı
- **WHEN** uygulama Windows'ta, DirectML destekli bir GPU'su olan makinede başlatılır
- **THEN** bakış modeli DirectML sağlayıcısıyla açılır

#### Scenario: GPU sağlayıcısı yok
- **WHEN** GPU sağlayıcısı yüklenemez ya da oturum açılamaz
- **THEN** model CPU sağlayıcısıyla açılır ve uygulama hata vermeden çalışmaya devam eder

### Requirement: AI sinyalinin açılma koşulu
Sistem ResNet34 sinyalini yalnızca iki koşul birlikte sağlanırsa açmalıdır (SHALL): aktif sağlayıcı bir GPU sağlayıcısıdır ve açılıştaki ısınma ölçümünde çıkarım medyanı 25 ms ya da altındadır. Aksi halde takip yalnızca irisle yapılmalıdır (MUST).

#### Scenario: Hızlı GPU
- **WHEN** model GPU'da açılır ve ısınma medyanı 25 ms ya da altındadır
- **THEN** her karede ResNet34 yaw/pitch hesaplanır ve AI sinyali açık kabul edilir

#### Scenario: Yalnızca CPU
- **WHEN** model yalnızca CPU sağlayıcısıyla açılabilir
- **THEN** AI sinyali kapalı kalır ve takip, FPS dahil, değişiklikten önceki iris davranışıyla aynıdır

#### Scenario: Yavaş GPU
- **WHEN** model GPU'da açılır ama ısınma medyanı 25 ms'nin üstündedir
- **THEN** AI sinyali kapalı kalır ve takip yalnızca irisle yapılır

### Requirement: Çalışırken çıkarım hatası
Takip sırasında bakış modeli çıkarımı hata verirse sistem AI sinyalini o oturum boyunca kapatmalı ve iris takibine kesintisiz devam etmelidir (SHALL).

#### Scenario: Sürücü hatası
- **WHEN** takip sürerken ResNet34 çıkarımı bir istisna fırlatır
- **THEN** takip iş parçacığı durmaz, aynı kareden itibaren yalnızca iris modeli kullanılır ve arayüze AI'ın kapandığı bildirilir

### Requirement: Aktif backend'in gösterimi
Ana pencere, takibin o an hangi sinyalle ve hangi donanımda çalıştığını göstermelidir (SHALL). Örnek: "Iris + AI · GPU (WebGPU)", "Iris + AI · GPU (DirectML)", "Iris · CPU".

#### Scenario: AI açık
- **WHEN** AI sinyali WebGPU üzerinde açıktır
- **THEN** durum etiketinde "Iris + AI" ve "GPU (WebGPU)" görünür

#### Scenario: AI kapalı
- **WHEN** AI sinyali kapalıdır
- **THEN** durum etiketinde "Iris" ve kapanma sebebine göre donanım (ör. "CPU") görünür
