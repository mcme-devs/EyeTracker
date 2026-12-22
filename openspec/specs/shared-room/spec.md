# shared-room Specification

## Purpose
Bir yayını izleyen kişilerin nereye baktığını, yayını açan kişinin ekranında göstermeyi tanımlar: oda kodu, bağlantı, işaretçiler ve ekran oranı.

## Requirements

### Requirement: Oda kodu ile katılma
Sistem yayıncının oda açıp bir kod paylaşmasını, izleyenlerin yalnızca bu kodla katılmasını sağlamalıdır (SHALL). Hiç kimseden sabit IP, port yönlendirme veya sertifika istememelidir (SHALL NOT).

#### Scenario: Kodla katılma
- **WHEN** izleyen, açık bir odanın kodunu yapıştırıp katılır
- **THEN** yayıncının listesinde adı, rengi ve bağlantı türüyle görünür

#### Scenario: Doğrudan yol yok
- **WHEN** iki ağ arasında doğrudan bağlantı kurulamaz
- **THEN** şifreli veri relay üzerinden iletilir ve bağlantı "relay ile" olarak gösterilir

#### Scenario: Yeniden başlatma
- **WHEN** yayıncı uygulamayı kapatıp yeniden oda açar
- **THEN** oda kodu değişmez

#### Scenario: Kişi çıkarma
- **WHEN** yayıncı birini odadan çıkarır
- **THEN** oda kodu yenilenir, eski kodla yeniden girilemez ve diğer katılanların bağlantısı sürer

#### Scenario: Bağlantı kopması
- **WHEN** izleyenin bağlantısı kendiliğinden kopar
- **THEN** sistem 2 dakika boyunca kendiliğinden yeniden bağlanmayı dener

### Requirement: Katılanların işaretçileri
Yayıncının ekranında her katılanın işaretçisi, kendi adı ve odada başka kimsede olmayan bir renkle görünmelidir (SHALL). İzleyenin kendi ekranındaki işaretçisi, yayında zaten göründüğü için varsayılan olarak gizlenmelidir (SHALL).

#### Scenario: Aynı renk
- **WHEN** izleyen, yayıncıyla aynı rengi kullanarak katılır
- **THEN** ona boş bir renk verilir ve bu renk kendi panelinde gösterilir

#### Scenario: Veri kesilmesi
- **WHEN** bir katılandan 0,8 saniye boyunca bakış verisi gelmez
- **THEN** işaretçisi solarak kaybolur

### Requirement: Ekran oranı düzeltmesi
Sistem izleyenin bakış noktasını, tam ekran yayının siyah bantlarını hesaptan düşerek yayıncının ekranına taşımalıdır (SHALL).

#### Scenario: Farklı oranlı ekran
- **WHEN** 21:9 ekranlı izleyen, 16:9 yayının sol kenarına bakar
- **THEN** işaretçi yayıncının ekranının sol kenarında görünür

#### Scenario: Siyah banda bakma
- **WHEN** izleyen, görüntünün belirgin biçimde dışındaki siyah banda bakar
- **THEN** işaretçisi yayıncının ekranında gösterilmez

### Requirement: Gönderilen veri
Sistem odaya yalnızca ad, renk ve bakış noktası göndermelidir (SHALL). Kamera görüntüsü gönderilmemelidir (SHALL NOT).

#### Scenario: Takip duraklatma
- **WHEN** izleyen takibi duraklatır
- **THEN** bakış verisi gönderilmez
