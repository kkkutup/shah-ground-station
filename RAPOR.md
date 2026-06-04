# Kestrel MK-1 — Proje Raporu

## Kestrel-mk1 ne yapıyor

Kestrel GNSS/GPS-denied bölgelerde yalnızca tekil kamera, FC üzerinde bulunan
barometre ve altimetreyi kullanarak uçuş sağlayabilen bi' proof-of-concept
hipervizördür. Yalnızca kontrollü ortamlarda denenen türdaşlarına kıyasla farkı
herhangi reinforcement eğitim aşaması içermemesidir. Teoride ilk kez bulunduğu
ortamlarda dahi verilen hedefleri tanımlayıp çeşitli yaklaşma manevraları
gerçekleştirebilir.

## neden böyle bi' yaklaşım

Saha koşullarında GNSS çoğu zaman ya jamming altında ya da hiç yok. Bu yüzden
konumu dışarıdan beslemek yerine, aracın yalnızca onboard sensörlerinden (tek
kamera + barometre/altimetre) çevreyi çıkarması hedeflendi. Konum tutuşu (x, y)
bilinçli olarak maskelendi; yalnızca z (irtifa) kullanılıyor, yani sistem GPS'siz
bi' FPV uçuşuna mümkün olduğunca yakın koşulda sınanıyor.

İkinci tasarım kararı kamerayı gövdeye sabit montelemek oldu. Jimbal yok; gövde
yalpaladıkça/yunusladıkça frame de sallanıyor. Bu, algılama katmanını gerçek uçuş
gürültüsüne maruz bırakıyor ve sistemin sabit, temiz görüntüye bağımlı kalmasını
engelliyor.

Reinforcement aşaması bilinçli olarak dışarıda bırakıldı. Hedef tanıma
open-vocabulary bi' detector üzerinden yürüdüğü için sistem önceden görmediği
sınıfları da prompt'la çağırabiliyor; bu da onu eğitildiği dağılıma kilitli
kalmaktan kurtarıyor.

## mimari

Kestrel iki ayrı process olarak koşar, ikisi de aynı makinede ama birbirinden
bağımsız. Haberleşme basit bi' dosya bus'ı üzerinden: bi' taraf annotated kamera
frame'ini ve telemetriyi diske yazar, diğeri okur.

**Controller.** Webots'un içinde `<extern>` client olarak koşar; asıl uçuşu yapan
kısım burası. Her 8 ms'lik tick'te IMU'yu, barometreyi ve kamerayı okur, Mavic 2
Pro stabilizasyon PID'lerini çalıştırır, engelden kaçınma ile aktif komutun
ürettiği intent'i birleştirip dört rotoru sürer. Depth estimation ve detection
gibi ağır işler ayrı worker thread'lerde, drop-old (eskiyi at) kuyrukla koşar.
Böylece modelin latency'si yalnızca algı oranını (FPS) düşürür; 8 ms'lik kontrol
loop'unu asla bloklamaz.

**Ground station.** Ayrı bi' process (`viewer.py`). Sadece paylaşılan
görüntü/telemetri dosyalarını okur ve komut dosyasına satır ekler; controller'ı
hiç import etmez. Bu yüzden iki tarafı bağımsızca restart edebilirsin. Paylaşılan
dosyalar `/tmp/…` altında (Windows'ta `C:\tmp\`) tutulur; iki process de aynı
makinede olduğu için bu yol hızlı bi' yerel mailbox gibi davranır.

## algılama katmanı

**Depth estimation.** Tek kameradan göreli derinlik için Depth-Anything-V2
(Small) kullanılıyor. Model GPU'da `float16` ile koşar ve frame başına 0–255
aralığında bi' relative depth map üretir (255 = en yakın). Engelden kaçınmanın
tek girdisi bu harita.

**Open-vocabulary detection.** Hedef tespiti YOLO-World (`yolov8s-world.pt`) ile.
Klasik detector'lardan farkı sabit bi' sınıf setine bağlı olmaması: çalışma
anında `set_classes(["car"])` ile istenen sınıf prompt'lanıyor ve hedef sınıf
ground station'dan canlı değiştirilebiliyor.

> YOLO-World CPU'da koşuyor. GPU'da iken runtime `set_classes()` çağrısı sınıf
> text-embedding'lerini CPU'da kurup cuda'ya taşımıyor, dolayısıyla `predict()`
> her frame device-mismatch'le patlayıp sessizce sıfır detection döndürüyor.
> CPU bunu komple bypass ediyor; latency'yi worker thread soğurduğu için uçuş
> loop'u etkilenmiyor.

**İki tracker.** Detection tek başına kararlı bi' kilit için yetmiyor: CPU'daki
YOLO saniyede yalnızca birkaç sonuç verir ve frame'ler arası boşluk oluşur. Bu
boşlukları iki tracker kapatıyor. Biri NCC (normalized cross-correlation) tabanlı
piksel tracker'ı; hedefin küçük bi' yamasını her frame'de (~3–8 ms) takip eder ve
multi-scale arama sayesinde araç yaklaşırken büyüyen hedefi de tutar. Diğeri IoU
multi-target tracker; ham YOLO çıktısını frame'ler boyunca süren `Track`
kayıtlarına çevirir, EMA smoothing ve hız tabanlı coast ile tek kötü frame'in izi
öldürmesini engeller. Miss budget kontrol tick'i cinsinden, 8 ms'lik loop'a göre
~1.5 s tolerans verecek şekilde kalibre edildi.

## uçuş ve engelden kaçınma

Stabilizasyon için Mavic 2 Pro referans PID yapısı kullanılıyor; her tick'te roll,
pitch, yaw IMU'dan okunup dört rotor itkisi hesaplanıyor. Konum için GPS kapalı,
yalnızca z (irtifa / barometre vekili) kullanılıyor; yani araç yana strafe atınca
eski konumuna kendiliğinden dönmez.

Engelden kaçınma depth map üzerinden reaktif çalışır: önce ufuk çizgisi altındaki
zemin gövde pitch'ine göre maskelenir, sonra yalnızca yakın bant (`NEAR_THRESHOLD`
üstü) engel sayılır. Tepki en yakın pikselin değerine değil, engelin kapladığı
alana göre kademeli artar. Yön seçimi follow-the-gap mantığıyla: araç en boş
sütuna doğru roll'le strafe atarak geçer; bu, "tehditten uzaklaş" yaklaşımının iki
yanlı engelde yarattığı sign-flip kararsızlığını önler. Gerekirse fren ve alçak
engel üstünden climb bileşenleri eklenir.

Kaçınma hover'da bile aktif. Proximity-gated olduğu için boş sahnede sıfır verir,
yalnızca bi' engel yaklaşınca strafe/climb ile uzaklaşır.

## komut sistemi (hipervizör)

Tüm yüksek seviye davranış bi' komut kuyruğu ve verb executor'ları üzerinden
yönetiliyor. Verb seti: `takeoff`, `land`, `hold`, `forward`, `turn`, `climb`,
`altitude`, `abort`, `look_for`, `approach`, `orbit`. Her tick'te aktif verb bi'
**ControlIntent** üretir; bu intent eksen-eksen olarak (brake / yaw / climb)
kaçınmayla merge edilir, yani verb hangi ekseni kaçınmaya bıraktığını bayrakla
söyler.

Kilitlenme veya `abort` gibi kendiliğinden bitmeyen durumlar **cooperative
preemption** ile çalışır: kuyruğa yeni komut gelince mevcut intent ona yer açıp
devreder. Bu sayede operatör ABORT'a basmadan da yeni komutla kontrolü alabilir.

## hedef arama ve kilitlenme

`find <nesne>` (`look_for` verb'ü) şu state machine'i koşar:

1. **SEARCH — volume sweep.** Tek noktada dönüp durmak yerine: olduğu yerde tam
   tur yaw atıp bakınma (SCAN) → yeni bi' heading'e nişan alma (TURN) → yeni bi'
   vantage'a translate (CRUISE). Her bacakta irtifa band'ları arasında geçer,
   yani tek bi' halka değil bi' hacim taranır.
2. **CONFIRM.** Eşleşen detection belirir belirmez sweep durur, hedef ortaya
   alınıp birkaç frame kararlı kaldığı doğrulanır; böylece hızlı yaw sırasındaki
   tek frame'lik glimpse kaçmaz.
3. **LOCK.** Araç olduğu yerde durur ve yalnızca nazik, rate-limited bi' yaw'la
   hedefi ortada tutar (üstüne uçmaz). Kilit preemptible'dır; başka komut gelince
   anında devreder.
4. **HIGH-SWEEP fallback.** Alçak arama süresi dolduğu hâlde hedef hiç
   bulunmazsa, araç dik tırmanışla yüksek bi' vantage'a (default 8 m, `sweep_alt`
   ile değişir) çıkar ve geniş alanı yukarıdan tarayan banked bi' orbit atar;
   orada da bulamazsa görevi kapatır.

Sağlamlaştırmalar: confidence floor'un altındaki ve mevcut kilitten uzağa
"teleport" eden detection'lar reddedilir (kenar false-positive'leri eler); NCC
tracker kilitten saparsa reset edilir; hedef anlık kaybolunca kısa bi' grace
penceresiyle yeniden yakalanmaya çalışılır.

## geliştirme sürecinde çözülen problemler

Projenin en çok zaman alan kısmı buydu; problemlerin çoğu gerçek uçuş log'larına
bakarak tek tek izole edilip çözüldü.

- **Hiç box çizilmiyordu:** kök neden YOLO'nun GPU'da runtime `set_classes()`
  device-mismatch'iydi → detector CPU'ya pinlendi.
- **Hedef sürekli kaybediliyordu:** tracker miss budget'ı 30 FPS varsayımına
  göreydi, 125 tick/s'lik loop'a göre yeniden ölçeklendi; ayrıca kilit, frame-frame
  konum veren NCC tracker'a bağlandı.
- **Kilit kenardaki false-positive'lere atlıyordu:** confidence floor + continuity
  (jump) gate + lateral EMA eklendi.
- **Kilitte hedef frame'den kayıyordu:** yaw gain fazla yüksek olduğundan hedef
  overshoot ediliyordu; gain düşürülüp deadband genişletildi ve clamp'lendi.
- **Yüksek irtifada araç takla atıyordu:** yukarıda kameranın gördüğü zemin,
  avoider tarafından "duvar" sanılıp roll ±3-4'e gidip osilasyonla flip
  yaratıyordu. Avoidance kapatılmak yerine bank authority sınırlandı; yani kaçınma
  hâlâ açık ama gövdeyi devirecek kadar yatamıyor.

## donanım kısıtları

Geliştirme 4 GB VRAM'lı bi' RTX 2050 üzerinde yapıldı ve bu kısıt model
yerleşimini doğrudan belirledi: depth modeli GPU'da `float16` (~250–400 MB), YOLO
CPU'da (hem device bug hem ~600 MB VRAM tasarrufu), tüm ağır işler ayrı
thread'lerde drop-old kuyrukla. Bu sayede 8 ms'lik kontrol loop'u modelin
latency'sinden etkilenmez.

## çalıştırma

Önce Webots açılıp dünya yüklenir; `<extern>` controller bağlantı beklemeye
geçer. Sonra controller başlatılır (`run_controller.ps1`), Webots'a bağlanıp uçuşa
hazır olur. En son ground station açılır (`viewer.py`) ve komut verilmeye başlanır.
Detaylı kurulum/kullanım `README.md`'de.

## sonuç ve eksikler

Sistem; tek kameradan engelden kaçınma, prompt'lanan hedefi tek başına arama,
bulunca kararlı kilitlenme ve bulamayınca yukarı çıkıp tarama davranışlarını
benzetimde sorunsuz yapıyor. İki-process tasarımı ağır algı modelleriyle gerçek
zamanlı kontrolü aynı anda mümkün kılıyor.

Eksikler de var. Depth relative (metrik değil), bu yüzden yüksek irtifada zemin
düzlemi engelden tam ayrıştırılamıyor (şimdilik bank authority limitiyle telafi
ediliyor). GPS pozisyon tutuşu yok, araç strafe atınca eski yerine dönmüyor.
Detection oranı CPU'daki YOLO ile sınırlı.

İleride zemin düzlemi irtifa ve roll'e duyarlı maskelenip yüksek irtifada full
authority kaçınma eklenebilir, hedef bulununca lock öncesi lockable bi' boyuta
kadar kontrollü yaklaşma yapılabilir, VLM pilot'un multi-frame reasoning'iyle daha
karmaşık görev planlaması kurulabilir.
