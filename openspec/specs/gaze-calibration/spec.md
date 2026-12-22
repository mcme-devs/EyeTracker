# gaze-calibration Specification

## Purpose
Kullanıcının bakışını ekran koordinatlarına eşleyen kalibrasyonu tanımlar. Kalibrasyon yalnızca iris ve iris+AI modellerini eğitir, çekim koşullarını denetler, gerçek sapmayı ölçer, uygun modeli seçer ve eski kalibrasyon dosyalarını kullanılabilir tutar.

## Requirements

### Requirement: Tek kalibrasyondan iki model
AI sinyali kalibrasyon boyunca açıksa sistem aynı örneklerden iki model eğitmelidir (SHALL): yalnızca iris özellikleriyle (7B) ve iris özelliklerine ResNet34 yaw/pitch eklenmiş haliyle (9B). AI kapalıysa yalnızca iris modeli eğitilmelidir (SHALL).

#### Scenario: AI açıkken kalibrasyon
- **WHEN** AI sinyali açıkken 13 noktalı kalibrasyon tamamlanır
- **THEN** iris ve iris+AI modelleri eğitilir ve kalibrasyon özeti iki modelin hatasını (CV RMSE) gösterir

#### Scenario: AI kapalıyken kalibrasyon
- **WHEN** AI sinyali kapalıyken kalibrasyon tamamlanır
- **THEN** yalnızca iris modeli eğitilir ve dosyaya iris+AI modeli yazılmaz

### Requirement: Kullanılacak modelin seçimi
Tahmin sırasında, AI sinyali açıksa ve iris+AI modeli varsa sistem o modeli kullanmalıdır (SHALL). Bu koşullardan biri eksikse iris modeli kullanılmalıdır (SHALL).

#### Scenario: AI ile kalibre edilip GPU'suz açılış
- **WHEN** iris+AI modeli içeren bir kalibrasyon yüklüdür ama bu oturumda AI sinyali kapalıdır
- **THEN** aynı dosyadaki iris modeli kullanılır ve yeniden kalibrasyon istenmez

#### Scenario: Oturum içinde AI kapanırsa
- **WHEN** iris+AI modeli kullanılırken AI sinyali hata nedeniyle kapanır
- **THEN** sonraki tahminler iris modeliyle yapılır

### Requirement: Kalibrasyon dosyası biçimi
Sistem kalibrasyonu `version: 7` olarak kaydetmelidir (SHALL). Dosya iris modelini her zaman, iris+AI modelini yalnızca eğitildiyse içermelidir. Bozuk ya da tanınmayan dosyalar bugünkü gibi reddedilmelidir (MUST).

#### Scenario: Kaydetme
- **WHEN** AI açıkken yapılan bir kalibrasyon kaydedilir
- **THEN** `data/calibration.json` dosyasında `version: 7`, iris modeli ve iris+AI modeli bulunur ve dosya yeniden yüklendiğinde aynı tahminleri verir

#### Scenario: Bozuk dosya
- **WHEN** kalibrasyon dosyasındaki ağırlık boyutları beklenenle uyuşmaz
- **THEN** dosya yüklenmez ve uygulama kalibrasyonsuz açılır

### Requirement: Eski v6 kalibrasyon uyumluluğu
Sistem `version: 6` kalibrasyon dosyalarını iris modeli olarak yüklemelidir (SHALL). AI sinyali açıkken yalnızca iris modeli yüklüyse arayüz, AI için bir kez yeniden kalibrasyon yapılmasını önermelidir (SHALL).

#### Scenario: Eski dosya ile açılış
- **WHEN** değişiklikten önce kaydedilmiş bir v6 `calibration.json` ile uygulama açılır
- **THEN** kalibrasyon yüklenir, tahminler değişiklikten önceki sürümle aynıdır ve dosya kullanıcı yeniden kalibre edene kadar değiştirilmez

#### Scenario: Eski dosya ve AI açık
- **WHEN** v6 dosyası yüklüdür ve AI sinyali açıktır
- **THEN** iris modeli kullanılır ve ana pencerede AI için yeniden kalibrasyon önerisi görünür

### Requirement: Kalibrasyon öncesi kontrol
Kalibrasyon başlamadan önce sistem kamera görüntüsünü, yüzün kadrajdaki yerini, mesafeyi, ışığı ve kare hızını göstermeli, sorun varsa ne yapılacağını yazmalıdır (SHALL). Uyarılar başlamayı engellememeli (MUST NOT), yüz görünmüyorsa başlatma kapalı olmalıdır (SHALL).

#### Scenario: Karanlık yüz
- **WHEN** yüz karanlıktır ya da görüntü karıncalıdır
- **THEN** ışık satırı uyarıya döner ve kullanıcıya önüne ışık koyması söylenir

#### Scenario: Uygun olmayan mesafe
- **WHEN** yüz kameraya çok uzak ya da çok yakındır
- **THEN** mesafe satırı yaklaşmayı ya da geri çekilmeyi önerir

#### Scenario: Önizleme kapalıyken
- **WHEN** kontrol panelinde önizleme kapalıdır
- **THEN** görüntü yalnızca kontrol sırasında gösterilir, sonra önizleme yeniden kapanır

### Requirement: Göz ve baş hareketinin birlikte örneklenmesi
Izgara noktalarında sistem kullanıcıdan önce gözüyle bakmasını, sonra başını yavaşça noktaya çevirmesini istemelidir (SHALL). Baş hareketi örnek toplamayı durdurmamalıdır (MUST NOT).

#### Scenario: Başını çevirmeyen kullanıcı
- **WHEN** kullanıcı noktalara yalnızca gözleriyle bakar
- **THEN** kalibrasyon aynı sürede tamamlanır ve model eğitilir

### Requirement: Uymayan noktaların tekrarı
Sistem, diğer noktalardan eğitilen modele belirgin biçimde uymayan ızgara noktalarını (en çok üç tane) bir kez yeniden ölçmeli ve eski örneklerin yerine yenilerini kullanmalıdır (SHALL).

#### Scenario: Başka yere bakılan nokta
- **WHEN** kullanıcı bir ızgara noktasında başka bir yere bakmıştır
- **THEN** o nokta ızgaradan sonra yeniden gösterilir ve model yeni örneklerle eğitilir

### Requirement: Ölçülen sapma ve onay
Eğitimden sonra sistem, eğitimde kullanılmayan beş noktada sapmayı ölçmeli ve sonucu göstermelidir (SHALL). Ekranın fiziksel boyutu biliniyorsa sapma santimetre, bilinmiyorsa piksel olarak yazılmalıdır (SHALL). Yeni kalibrasyon yalnızca kullanıcı kaydederse kullanılmalıdır (MUST).

#### Scenario: Sonucu kaydetme
- **WHEN** kullanıcı sonuç ekranında kaydetmeyi seçer
- **THEN** yeni kalibrasyon kullanılmaya başlar ve ölçülen noktalar dosyaya yazılır

#### Scenario: Vazgeçme
- **WHEN** kullanıcı herhangi bir aşamada kalibrasyonu iptal eder
- **THEN** önceki kalibrasyon ve dosyası değişmez

#### Scenario: Yüksek sapma
- **WHEN** ölçülen sapma "Orta" düzeydedir
- **THEN** sonuç ekranı önce yeniden kalibre etmeyi önerir

#### Scenario: Yeni kalibrasyon daha kötüyse
- **WHEN** aynı kontrol noktalarında yeni kalibrasyonun ortalama sapması kullanılan kalibrasyonunkinden %20'den fazla yüksektir
- **THEN** sonuç ekranı iki sapmayı da gösterir ve önce eskisini korumayı önerir
