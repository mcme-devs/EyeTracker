# gaze-calibration Specification

## Purpose
Kullanıcının bakışını ekran koordinatlarına eşleyen kalibrasyonu tanımlar. Kalibrasyon yalnızca iris ve iris+AI modellerini eğitir, göz ve baş hareketini ayrı ayrı öğrenir, gerçek sapmayı ölçer, uygun modeli seçer ve eski kalibrasyon dosyalarını kullanılabilir tutar.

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

### Requirement: Göz ve baş hareketinin ayrı öğrenilmesi
Izgara noktalarında sistem kullanıcıdan başını sabit tutmasını istemeli ve baş başlangıç duruşundan ayrıldığında örnek toplamayı durdurmalıdır (SHALL). Izgaradan sonra üç sabit noktada, kullanıcı noktaya bakarken başını dört yöne çevirdiği örnekler toplanmalıdır (SHALL).

#### Scenario: Izgara noktasında baş dönerse
- **WHEN** kullanıcı bir ızgara noktasına bakarken başını çevirir
- **THEN** o noktanın örnekleri silinir, ekranda uyarı görünür ve baş eski duruşuna dönünce toplama yeniden başlar

#### Scenario: Oturuş değişirse
- **WHEN** baş 3 saniye boyunca yeni bir duruşta kalır
- **THEN** yeni duruş başlangıç duruşu sayılır ve kalibrasyon sürer

#### Scenario: Baş çevrilemezse
- **WHEN** bir baş adımında 15 saniye içinde dört yön tamamlanmaz
- **THEN** o ana kadar yeterli örneği olan yönler kullanılır ve sonraki adıma geçilir

### Requirement: Uymayan noktaların tekrarı
Sistem, diğer noktalardan eğitilen modele belirgin biçimde uymayan ızgara noktalarını (en çok üç tane) bir kez yeniden ölçmeli ve eski örneklerin yerine yenilerini kullanmalıdır (SHALL).

#### Scenario: Başka yere bakılan nokta
- **WHEN** kullanıcı bir ızgara noktasında başka bir yere bakmıştır
- **THEN** o nokta baş adımlarından sonra yeniden gösterilir ve model yeni örneklerle eğitilir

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
