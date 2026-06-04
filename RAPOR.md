# SHAH Yer Kontrol İstasyonu — Proje Raporu

**Otonom algılama ve kontrol yeteneğine sahip Mavic 2 Pro insansız hava aracının
Webots ortamında benzetimi ve yer kontrol istasyonu**

---

## 1. Özet

Bu projede, Webots robotik benzetim ortamında modellenmiş bir **Mavic 2 Pro**
dört rotorlu insansız hava aracının (İHA), tek kameralı (monoküler) görüntü
üzerinden **derinlik kestirimi** ve **açık sözlüklü nesne algılama** kullanarak
çevresini algılaması, **engellerden reaktif olarak kaçınması** ve adıyla
belirtilen bir hedefi (ör. "araba", "insan") **otonom olarak araması, üzerine
kilitlenmesi ve takip etmesi** sağlanmıştır. Sisteme ek olarak, uçuş sırasında
canlı izleme ve komut verme imkânı sunan bir **yer kontrol istasyonu** (Ground
Control Station, GCS) geliştirilmiştir.

Sistem, ağır yapay zekâ modellerinin 8 ms'lik uçuş kontrol döngüsünü
kilitlememesi için **iki ayrı süreç** olarak tasarlanmış ve bu iki süreç basit
bir **dosya tabanlı veri yolu** üzerinden haberleşmektedir.

---

## 2. Giriş ve Amaç

Modern İHA uygulamalarında; GPS'in güvenilmez veya hiç bulunmadığı ortamlarda,
hava aracının yalnızca kendi sensörlerinden gelen veriyle çevreyi anlaması,
engellerden kaçınması ve verilen bir görevi yerine getirmesi giderek önem
kazanmaktadır. Bu çalışmanın amacı, gerçek bir İHA'ya taşınabilecek bir
**algılama–karar–kontrol** zincirinin, güvenli ve tekrarlanabilir bir benzetim
ortamında uçtan uca gerçeklenmesidir.

Projenin hedefleri:

- Tek kameradan **derinlik** çıkararak engellerden kaçınmak,
- Önceden eğitilmiş sınıflarla sınırlı kalmadan, **metinle belirtilen herhangi
  bir nesneyi** algılayabilmek,
- Hedefi **otonom olarak arayıp** bulunca üzerinde **kararlı bir kilit**
  oluşturmak,
- Tüm bunları gerçekçi bir uçuş dinamiği (sabit gövdeye monteli FPV kamera,
  GPS'siz konum) altında çalıştırmak,
- Operatöre canlı görüntü ve komut arayüzü sağlamak.

> **Not (FPV kamera):** Kamera gövdeye sabitlenmiştir; jimbal stabilizasyonu
> yoktur. Böylece gövde yalpaladıkça/yunusladıkça görüntü de sallanır ve algılama
> katmanı gerçek uçuş koşullarına benzer bir zorlukla sınanır.

---

## 3. Sistem Mimarisi

Sistem birbirinden bağımsız çalışan iki süreçten oluşur:

```
 ┌──────────────────────────────┐      Dosya veri yolu (Windows'ta C:\tmp\)     ┌──────────────────────────┐
 │  Webots + Denetleyici         │  mavic_view.png   (üzeri çizimli kamera)     │  Yer İstasyonu (viewer)  │
 │  (mavic_avoider.py)           │ ────────────────────────────────────────────▶│  - canlı görüntü + HUD   │
 │                               │  mavic_status.json (telemetri, algılamalar)   │  - düğmeler & konsol     │
 │  • 8 ms uçuş kontrol döngüsü  │                                               │  - VLM pilot (opsiyonel) │
 │  • PID dengeleme              │◀──────────────────────────────────────────── │                          │
 │  • derinlik + YOLO iş parçacığı│  mavic_commands.jsonl (satır başına 1 komut) └──────────────────────────┘
 └──────────────────────────────┘
```

**Denetleyici (controller).** Webots içinde `<extern>` (harici) istemci olarak
çalışır. Her 8 ms'lik adımda IMU (eylemsizlik ölçüm birimi), GPS ve kamera
verisini okur; Mavic 2 Pro dengeleme PID'lerini çalıştırır; engelden kaçınma ve
aktif komutun ürettiği "niyeti" (intent) birleştirir ve dört rotoru sürer.

**Eşzamansız iş parçacıkları (asenkron).** Derinlik kestirimi ve nesne algılama
gibi ağır işlemler ayrı **arka plan iş parçacıklarında** (worker thread)
çalıştırılır. Bu iş parçacıkları "eskiyi-at" (drop-old) kuyruğu kullanır:
işlenemeyen kareler birikmek yerine atılır. Böylece modellerin gecikmesi yalnızca
algı oranını (FPS) düşürür; 8 ms'lik kontrol döngüsünü **asla bloklamaz**.

**Yer istasyonu.** Ayrı bir süreçtir (`viewer.py`). Yalnızca paylaşılan görüntü
ve telemetri dosyalarını okur, komut dosyasına satır ekler. Denetleyiciyi hiç
import etmez; bu sayede iki taraf birbirinden bağımsız olarak yeniden
başlatılabilir.

**Veri yolu.** Paylaşılan dosyalar `/tmp/…` altında tutulur; Windows üzerinde bu
yol `C:\tmp\`'ye karşılık gelir. İki süreç de aynı makinede çalıştığından bu yol,
hızlı bir yerel "posta kutusu" işlevi görür. Kullanılan dosyalar:
`mavic_view.png` (işlenmiş kamera karesi), `mavic_raw.png` (ham kare),
`mavic_status.json` (telemetri + algılamalar), `mavic_commands.jsonl` (komutlar).

---

## 4. Algılama Katmanı

### 4.1. Derinlik kestirimi (Depth-Anything-V2)

Tek kameralı görüntüden, **Depth-Anything-V2 (Small)** modeli ile karelere göre
**göreli derinlik haritası** üretilir. Model, GPU üzerinde `float16` (yarım
hassasiyet) ile çalıştırılarak bellek tüketimi düşük tutulur. Çıktı 0–255
aralığında göreli bir derinliktir (255 = en yakın). Bu harita, engelden kaçınma
algoritmasının tek girdisidir.

### 4.2. Açık sözlüklü nesne algılama (YOLO-World)

Hedef tespiti için **YOLO-World** (`yolov8s-world.pt`) kullanılır. Klasik
dedektörlerden farkı, sabit bir sınıf kümesiyle sınırlı olmamasıdır:
`set_classes(["araba"])` çağrısıyla **metinle belirtilen herhangi bir sınıf**
çalışma anında tanımlanabilir. Hedef sınıfı, yer istasyonundan canlı olarak
değiştirilebilir.

> **Tasarım kararı — YOLO neden CPU'da çalışıyor?** YOLO-World'ün çalışma anındaki
> `set_classes()` çağrısı, sınıf metin gömmelerini (text embeddings) CPU'da
> oluşturur ve GPU'ya taşımaz. Model GPU'da iken `predict()` bu yüzden her karede
> "tensörler farklı cihazlarda" hatası verir ve **sessizce sıfır algılama**
> döndürür. Dedektör CPU'da çalıştırılarak bu sorun kökünden çözülmüştür;
> gecikmeyi ayrı iş parçacığı soğurduğundan uçuş döngüsü etkilenmez.

### 4.3. İzleyiciler (tracker)

Algılama tek başına kararlı bir kilit için yeterli değildir; CPU'da çalışan YOLO
saniyede yalnızca birkaç kez sonuç üretir ve kareler arası boşluklar oluşur. Bu
yüzden iki tamamlayıcı izleyici kullanılır:

- **NCC piksel izleyici (`target_tracker.py`).** Normalleştirilmiş çapraz
  korelasyon (Normalized Cross-Correlation) ile hedefin görüntü yamasını her
  karede (≈3–8 ms) takip eder; çok ölçekli arama sayesinde İHA yaklaşırken
  büyüyen hedefi de izleyebilir. YOLO sonuçları arasındaki boşlukları **kare-kare
  doldurur**.
- **IoU çoklu hedef izleyici (`detector.py`).** Ham YOLO çıktısını, kareler
  boyunca süren `Track` kayıtlarına dönüştürür; kesişim/birleşim (IoU) ile eşleme,
  EMA yumuşatma ve hız tabanlı kestirim (coast) kullanır. Tek kötü kare bir izi
  öldürmez. "Iskalama bütçesi" (miss budget) kontrol **tıkları** cinsindendir; 8
  ms'lik döngüye göre yaklaşık 1,5 s'lik bir tolerans verecek şekilde
  ayarlanmıştır.

---

## 5. Kontrol Katmanı

### 5.1. Uçuş dengeleme (PID)

Her adımda gövdenin yalpa (roll), yunuslama (pitch) ve sapma (yaw) açıları
IMU'dan okunur. Mavic 2 Pro referans denetleyicisinin **PID** yapısı kullanılarak
dört rotor itkisi (FL, FR, RL, RR) hesaplanır. Dikey eksende yalnızca `z`
(yükseklik / barometre vekili) kullanılır; gerçek FPV koşulunu yansıtmak için
`x, y` konumları (GPS) **maskelenmiştir**.

### 5.2. Engelden kaçınma (derinlik tabanlı)

Derinlik haritası üzerinden reaktif kaçınma üretilir:

1. **Zemin maskesi:** Ufuk çizgisinin altındaki satırlar (zemin) gövde yunuslama
   açısına göre hesaplanıp sıfırlanır.
2. **Yakınlık eşiği:** Yalnızca en yakın bant (`NEAR_THRESHOLD` üzeri) "engel"
   sayılır.
3. **Alan tabanlı devreye girme:** Tepki, en yakın pikselin değerine değil,
   engelin kapladığı **alana** göre kademeli olarak artar.
4. **Boşluğu izleme (follow-the-gap):** İki yandaki engel arasındaki en boş
   sütuna doğru yalpa (roll) verilerek geçilir; bu, "engelden uzaklaş"
   yaklaşımının iki taraflı engelde yarattığı kararsızlığı önler.
5. **Dikey ve frenleme:** Alçak engellerin üzerinden tırmanma ve ileri hızı
   azaltma (brake) bileşenleri eklenir.

Kaçınma, **boşta beklerken (hover) bile etkindir**: yakınlık eşiğine bağlı
olduğundan boş bir sahnede tepki vermez, ancak bir engel yaklaşınca İHA yana
kayarak/tırmanarak uzaklaşır.

### 5.3. Komut sistemi (Hypervisor)

Tüm yüksek seviyeli davranışlar, bir komut kuyruğu ve fiil (verb) yürütücüleri
üzerinden yönetilir (`commands.py`). Desteklenen fiiller:

| Fiil       | İşlev                                                  |
|------------|-------------------------------------------------------|
| `takeoff`  | Belirtilen irtifaya kalkış                            |
| `land`     | İniş                                                   |
| `hold`     | Olduğu yerde asılı kalma                               |
| `forward`  | İleri uçuş (süre, hız)                                 |
| `turn`     | Sapma ile dönüş (açı, oran)                            |
| `climb`    | Göreli irtifa değişimi                                 |
| `altitude` | Mutlak irtifaya geçiş                                  |
| `abort`    | Sert asılı kalma + kuyruğu boşaltma                    |
| `look_for` | Hedefi ara → onayla → kilitlen                         |
| `approach` | Hedefe doğru yaklaş                                    |
| `orbit`    | Hedefin etrafında dönme                                |

Her tıkta yürütücü bir **ControlIntent** (kontrol niyeti) üretir; bu niyet
eksen-eksen olarak kaçınma ile birleştirilir. Niyet, hangi eksenlerde kaçınmaya
izin verdiğini (fren / yalpa / tırmanma) bayraklarla belirtir.

**İşbirlikçi önceleme (cooperative preemption).** Kilitlenme veya `abort` gibi
"kendiliğinden bitmeyen" durumlar, kuyruğa yeni bir komut geldiğinde ona yer
açacak şekilde **kendiliğinden devreder**. Bu mekanizma sayesinde operatör, ABORT
basmadan da yeni bir komutla kontrolü devralabilir.

---

## 6. Otonom Hedef Arama ve Kilitlenme

`find <nesne>` komutu (`look_for` fiili) aşağıdaki durum makinesini çalıştırır:

1. **ARAMA (SEARCH) — hacim taraması.** Tek noktada dönmek yerine üç fazlı bir
   tarama yapılır: olduğu yerde tam tur dönerek bakınma (SCAN) → yeni bir yöne
   nişan alma (TURN) → yeni bir gözlem noktasına ilerleme (CRUISE). Her bacakta
   irtifa bantları arasında geçilerek tek bir halka değil, bir **hacim** taranır.

2. **ONAYLAMA (CONFIRM).** Eşleşen bir algılama belirir belirmez tarama durdurulur;
   hedef ortaya alınır ve birkaç kare boyunca kararlı kaldığı doğrulanır. Böylece
   hızlı dönüş sırasındaki **tek karelik bir bakış** kaçırılmaz.

3. **KİLİTLENME (LOCK).** İHA **olduğu yerde durur** ve yalnızca nazik, hız
   sınırlı bir sapma ile hedefi ortada tutar (üzerine uçmaz). Kilit
   **devredilebilirdir**: başka bir komut (Orbit, Approach, Hold) verildiğinde
   anında devreder.

4. **YÜKSEK İRTİFA TARAMASI (HIGH-SWEEP).** Alçak arama, süresi içinde hedefi hiç
   bulamazsa İHA yüksek bir gözlem noktasına (öntanımlı 8 m, `sweep_alt` ile
   değiştirilebilir) **dik olarak tırmanır** ve geniş bir alanı yukarıdan tarayan
   yatık bir yörünge uçuşu yapar. Bulamazsa görevi sonlandırır.

**Sağlamlaştırmalar.** Güven eşiğinin altındaki ve mevcut kilitten çok uzağa
"ışınlanan" algılamalar reddedilir (kenardaki yanlış pozitifleri eler); NCC
izleyici kilitten saparsa sıfırlanır; hedef anlık kaybolduğunda kısa bir bekleme
penceresiyle yeniden yakalanmaya çalışılır.

### 6.1. Geliştirme sürecinde çözülen başlıca problemler

Proje, yinelemeli olarak gerçek benzetim kayıtları (log) incelenerek geliştirildi:

- **Algılama hiç kutu çizmiyordu:** Kök neden, YOLO'nun GPU'da `set_classes()`
  cihaz uyuşmazlığıydı → dedektör CPU'ya sabitlendi.
- **Hedef sürekli kaybediliyordu:** İz iskalama bütçesi 30 FPS varsayımıyla
  ayarlıydı; 125 tık/s'lik döngüye göre yeniden ölçeklendi. Ayrıca kilit,
  kare-kare konum veren NCC izleyiciye bağlandı.
- **Kilit kenardaki yanlış pozitiflere atlıyordu:** Güven tabanı + süreklilik
  (sıçrama) kapısı + EMA yumuşatma eklendi.
- **Kilitte hedef çerçeveden kayıyordu:** Sapma kazancı çok yüksek olduğundan
  hedef aşılıyordu; kazanç düşürülüp ölü bant genişletildi ve sınırlandı.
- **Yüksek irtifada İHA takla atıyordu:** Yukarıda kameranın gördüğü **zemin**,
  kaçınma tarafından "duvar" sanılıp çok sert yalpa veriliyordu; kaçınma kapalı
  edilmek yerine **yalpa yetkisi sınırlandırıldı** (kaçınma açık kalır, ancak
  takla attıracak kadar yatamaz).

---

## 7. Donanım ve Performans Kısıtları

Geliştirme, **4 GB VRAM** belleğe sahip bir RTX 2050 üzerinde yapılmıştır. Bu
kısıt, model yerleşimini doğrudan belirlemiştir:

- Derinlik modeli GPU'da `float16` ile (~250–400 MB),
- YOLO-World CPU'da (hem cihaz hatası hem de ~600 MB VRAM tasarrufu için),
- Tüm ağır işler ayrı iş parçacıklarında, "eskiyi-at" kuyruklarıyla.

Bu sayede 8 ms'lik kontrol döngüsü modellerin gecikmesinden etkilenmez.

---

## 8. Çalıştırma Talimatları

1. **Webots'u açın** ve `worlds/obstacle_avoidance.wbt` dünyasını yükleyin.
   Denetleyici alanı `<extern>` olduğundan Webots "port 1234'te bağlantı
   bekleniyor" mesajını yazar.
2. **Denetleyiciyi başlatın:** PowerShell'de `.\run_controller.ps1`.
3. **Yer istasyonunu başlatın:** `.\venv\Scripts\python.exe viewer.py`
   (veya her ikisini birden açan `.\start_all.ps1`).

Ortam değişkenleri `.env` dosyasından okunur (`.env.example`'dan kopyalanır).
Kurulum ve kullanım ayrıntıları `README.md` dosyasında verilmiştir.

---

## 9. Sonuçlar, Sınırlamalar ve Gelecek Çalışma

**Sonuçlar.** Geliştirilen sistem; tek kameradan engellerden kaçınma, metinle
belirtilen hedefi otonom arama, kararlı kilitlenme ve yüksek irtifa yedek
taraması davranışlarını benzetim ortamında başarıyla gerçekleştirmektedir. İki
süreçli mimari, ağır algı modelleriyle gerçek zamanlı kontrolün bir arada
çalışmasını mümkün kılmıştır.

**Sınırlamalar.**
- Derinlik **görelidir** (metrik değildir); bu yüzden yüksek irtifada zemin
  düzlemi engelden tam ayrıştırılamaz (yalpa yetkisi sınırıyla telafi edilmiştir).
- GPS konum tutuşu yoktur; İHA yana kayınca eski konumuna kendiliğinden dönmez.
- Algılama oranı, CPU üzerinde çalışan YOLO ile sınırlıdır.

**Gelecek çalışma.**
- Zemin düzlemini irtifa ve yalpaya duyarlı maskeleyerek yüksek irtifada **tam
  güçlü** kaçınma,
- Hedef bulunduğunda kilitlenmeden önce kilitlenebilir bir boyuta kadar kontrollü
  yaklaşma,
- VLM pilotun çok-kareli akıl yürütmesiyle daha karmaşık görev planlaması.

---

## 10. Dosya Yapısı

```
controllers/mavic_avoider/
  mavic_avoider.py   # ana denetleyici: uçuş döngüsü, PID'ler, iş parçacıkları
  commands.py        # hypervisor + fiil yürütücüleri (arama/kilit/yörünge/…)
  detector.py        # IoU çoklu hedef izleyici
models.py            # Depth-Anything-V2 + YOLO-World yükleyici
target_tracker.py    # NCC piksel izleyici
viewer.py            # yer istasyonu arayüzü + komut konsolu
vlm_pilot.py         # otonom görsel-dil (VLM) pilotu
llm_backend.py       # LM Studio / nano-gpt istemcisi
worlds/obstacle_avoidance.wbt   # Webots dünyası
```
