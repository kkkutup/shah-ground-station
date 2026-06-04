# SHAH Yer Kontrol İstasyonu — Proje Raporu

## Proje ne yapıyor

Bu projede Webots benzetim programında bir Mavic 2 Pro drone'u uçurduk. Drone
tek bir kameradan gördüğü görüntüyle çevresini anlıyor, önündeki engellerden
kaçıyor ve kendisine söylediğimiz bir nesneyi (mesela "araba") tek başına arayıp
buluyor, bulunca da üstüne kilitlenip takip ediyor. Ayrıca uçuşu canlı izlemek ve
drone'a komut vermek için ayrı bir kontrol ekranı (yer istasyonu) yaptık.

## Neden böyle yaptık

Gerçek hayatta drone'lar her zaman GPS bulamaz veya GPS güvenilir olmayabilir.
Bu yüzden drone'un sadece kendi kamerasıyla çevreyi anlaması, engele çarpmaması ve
verdiğimiz görevi yapması önemli. Biz de bunu güvenli bir şekilde denemek için
gerçek bir drone yerine benzetim ortamında çalıştık. Kamerayı drone'un gövdesine
sabitledik, yani kamera drone'la birlikte sallanıyor. Bu da gerçek bir FPV
uçuşuna daha çok benziyor ve algılamayı daha zorlu hale getiriyor.

## Sistem nasıl kurulu

Program iki ayrı parçadan oluşuyor ve bu iki parça birbirine dosyalar üzerinden
mesaj yolluyor.

Birinci parça denetleyici. Bu kısım Webots'un içinde çalışıyor ve asıl uçuşu o
yapıyor. Her 8 milisaniyede bir drone'un eğim açılarını, yüksekliğini ve kamera
görüntüsünü okuyor, motorları ona göre sürüyor. Derinlik ve nesne tanıma gibi ağır
işleri ayrı bir iş parçacığında (thread) yapıyor. Böylece bu işler yavaş olsa bile
asıl uçuş döngüsünü yavaşlatmıyor; sadece görüntü işleme hızı biraz düşüyor.

İkinci parça yer istasyonu. Bu da bizim baktığımız ekran. Kamerayı, drone'un
durumunu gösteriyor ve buradan komut yazabiliyoruz. Bu iki parça birbirinden
bağımsız çalışıyor, yani birini kapatıp açsak bile diğeri etkilenmiyor. İkisi de
aynı bilgisayarda çalıştığı için aralarındaki dosyalar bir tür posta kutusu gibi
çalışıyor.

## Kullandığımız parçalar

**Derinlik tahmini.** Tek kameralı görüntüden derinlik çıkarmak için
Depth-Anything-V2 adlı bir model kullandık. Bu model her kare için bir derinlik
haritası veriyor, yani görüntüde neyin yakın neyin uzak olduğunu söylüyor.
Engelden kaçınma sadece bu haritayı kullanıyor.

**Nesne tanıma.** Hedefi bulmak için YOLO-World kullandık. Bunun güzel tarafı,
önceden belirli sınıflara takılı kalmaması. Yani çalışırken "araba" yazınca o
anda arabayı arıyor, "insan" yazınca insanı arıyor. Hedefi yer istasyonundan
istediğimiz zaman değiştirebiliyoruz.

**İki ayrı takipçi.** Sadece tanıma yetmiyor çünkü YOLO bilgisayarın işlemcisinde
çalıştığı için saniyede sadece birkaç kez sonuç veriyor ve arada boşluklar oluyor.
Bu boşlukları doldurmak için iki takipçi kullandık. Biri hedefin küçük bir
görüntü parçasını her karede takip ediyor. Diğeri ise YOLO'nun sonuçlarını
birbirine bağlayıp tek bir kötü karede hedefi kaybetmemizi engelliyor.

## Drone nasıl uçuyor ve engelden kaçıyor

Drone'un dengede durması için Mavic'in hazır PID kontrolcüsünü kullandık. Her
adımda eğim açılarına bakıp dört motorun gücünü ayarlıyor. Konum için GPS'i
kapattık, sadece yükseklik bilgisini kullanıyoruz. Yani drone yana kayınca eski
yerine kendi kendine dönmüyor, çünkü nerede olduğunu bilmiyor.

Engelden kaçınma şöyle çalışıyor: derinlik haritasında önce zemini siliyoruz,
sonra sadece yakın olan kısımları engel sayıyoruz. Eğer önümüz kapalıysa drone en
boş tarafa doğru yana kayarak geçiyor, gerekirse yavaşlıyor veya biraz yükseliyor.
Bu kaçınma drone havada beklerken bile açık. Ortalık boşken bir şey yapmıyor ama
bir şey yaklaşınca kenara çekiliyor.

## Komutlar

Drone'a yer istasyonundan komut veriyoruz. Düğmelerle kalkış, iniş, bekleme,
yaklaşma, etrafında dönme gibi şeyleri yapabiliyoruz. Ayrıca konsola komut da
yazabiliyoruz. Mesela "takeoff 2" yazınca 2 metreye kalkıyor, "forward 5 0.7"
yazınca 5 saniye ileri gidiyor, "find araba" yazınca arabayı aramaya başlıyor.
"abort" yazınca her şeyi bırakıp havada bekliyor.

## Hedefi arama ve kilitlenme

"find araba" dediğimizde drone şu adımları izliyor:

Önce arıyor. Tek bir yerde dönüp durmak yerine, olduğu yerde tam tur dönüp etrafa
bakıyor, sonra başka bir yöne dönüp biraz ilerliyor ve oradan tekrar bakıyor.
Ayrıca farklı yüksekliklerde de bakıyor. Böylece tek bir noktadan değil, geniş bir
alandan tarama yapmış oluyor.

Bir şey görünce hemen durup kontrol ediyor. Arabayı görür görmez taramayı
durduruyor, arabayı ortaya alıyor ve birkaç kare boyunca gerçekten orada olduğunu
doğruluyor. Bu sayede hızlı dönerken bir anlık yanlış görüntüye kanmıyor.

Sonra kilitleniyor. Drone olduğu yerde duruyor ve sadece yavaşça dönerek arabayı
ekranın ortasında tutuyor, üstüne uçmuyor. Bu sırada başka bir komut versek hemen
ona geçiyor.

Eğer aşağıda ararken arabayı hiç bulamazsa drone yukarı çıkıyor. Yaklaşık 8
metreye dik olarak tırmanıyor ve yukarıdan geniş bir alanı dönerek tarıyor. Orada
da bulamazsa görevi bitiriyor.

## Geliştirirken çıkan sorunlar ve nasıl çözdük

Bu projede en çok zaman alan kısım bu oldu. Birçok problemi gerçek uçuş
kayıtlarına bakarak tek tek bulduk ve düzelttik.

İlk başta hiç kutu çizilmiyordu, yani nesne tanıma çalışmıyordu. Sebebi YOLO'nun
GPU'da çalışırken sınıf isimlerini düzgün ayarlayamamasıydı. YOLO'yu işlemcide
(CPU) çalıştırınca sorun çözüldü.

Sonra hedefi sürekli kaybediyorduk. Bunun bir sebebi takipçinin ayarlarının yanlış
zaman birimine göre yapılmış olmasıydı, düzelttik. Bir diğer sebebi de kilidin
yavaş gelen tanıma sonuçlarına bağlı olmasıydı; her karede çalışan görüntü
takipçisine bağlayınca çok daha kararlı oldu.

Bir başka sorun, drone'un ekranın kenarındaki yanlış tanımalara atlamasıydı.
Düşük güvenli ve hedeften çok uzakta beliren tanımaları görmezden gelince bu
düzeldi.

Kilitlendikten sonra hedef yavaş yavaş kenara kayıp kayboluyordu. Sebebi drone'un
hedefi ortalamak için fazla sert dönmesiydi; dönüş gücünü azaltınca düzeldi.

En son, yukarıda tarama yaparken drone takla atıyordu. Çünkü yukarıdan bakınca
kamera zemini görüyor ve kaçınma sistemi zemini önündeki bir duvar sanıp çok sert
yatıyordu. Burada kaçınmayı tamamen kapatmak yerine sadece ne kadar yatabileceğini
sınırladık. Yani kaçınma hâlâ açık ama drone'u devirecek kadar yatamıyor.

## Donanım

Projeyi 4 GB ekran kartı belleği olan bir bilgisayarda geliştirdik. Bu bellek az
olduğu için derinlik modelini ekran kartında yarım hassasiyetle çalıştırdık, nesne
tanımayı ise işlemcide çalıştırdık. Bu sayede hem belleğe sığdı hem de uçuş döngüsü
yavaşlamadı.

## Nasıl çalıştırılır

Önce Webots'u açıp dünyayı yüklüyoruz, drone bağlantı beklemeye başlıyor. Sonra
denetleyiciyi başlatıyoruz, o da Webots'a bağlanıp uçmaya hazır oluyor. En son yer
istasyonunu açıyoruz ve komut vermeye başlıyoruz. Ayrıntılı kurulum ve kullanım
adımları README dosyasında var.

## Sonuç ve eksikler

Drone, tek kameradan engelden kaçma, söylediğimiz nesneyi tek başına arama,
bulduğunda üstüne kilitlenme ve bulamazsa yukarı çıkıp tarama işlerini benzetim
ortamında başarıyla yapıyor. İki parçalı tasarım sayesinde ağır görüntü işleme ile
gerçek zamanlı uçuş aynı anda sorunsuz çalışıyor.

Bazı eksikler de var. Derinlik gerçek metre cinsinden değil, sadece neyin daha
yakın olduğunu söylüyor; bu yüzden yüksekte zemini engelden tam ayıramıyoruz. GPS
olmadığı için drone yana kayınca eski yerine dönemiyor. Nesne tanıma da işlemcide
çalıştığı için hızı sınırlı.

İleride zemini yükseklik ve eğime göre daha iyi ayırarak yukarıda da tam güçlü
kaçınma eklenebilir, hedef bulununca kilitlenmeden önce biraz yaklaşması
sağlanabilir.
