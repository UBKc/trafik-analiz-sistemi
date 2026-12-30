# Trafik Analiz Sistemi

*An end-to-end traffic video analysis system: YOLO11n fine-tuned on UA-DETRAC, BoT-SORT tracking, per-class line counting, homography-based speed, wrong-way and red-light rules, served with FastAPI and a Streamlit dashboard in Docker.*

Önceki projelerimin hepsi tek görüntü üzerineydi: bir resim gelir, model kutu ya da sınıf verir. Bu projede **videodan başlayıp servise kadar giden bir sistem** kurmak istedim. Model araçları buluyor, takipçi aynı aracı kareler boyunca izliyor. Bunun üstüne kurallar geliyor: çizgiden geçen aracı sınıfıyla sayma, hız tahmini, yanlış yönde giden araç ve kırmızıda geçen araç. Sonuçlar bir API'den sorgulanıyor ve bir panoda gösteriliyor. Hepsi Docker ile iki servis olarak ayağa kalkıyor.

Her parçayı ayrı ölçtüm. Tespiti test setinde mAP ile, takibi HOTA / MOTA / IDF1 ile, sayımı gerçek etiketlerden çıkan sayımla karşılaştırdım. Hız, yanlış yön ve ışık için de nasıl ölçtüğümü ve nerede varsayım yaptığımı aşağıda yazdım.

![demo](sonuclar/demo.gif)

*İnce ayarlı YOLO11n + BoT-SORT, UA-DETRAC MVI_20035. Sarı çizgiler sayım çizgileri, mavi çerçeveler şeritler ve izin verilen yön, beyaz çerçeve hızın ölçüldüğü bölge. Bu video eğitim setinden. Hız kalibrasyonu yapabildiğim tek kamera bu olduğu için demoyu burada gösteriyorum, aşağıdaki tespit, takip, sayım, yanlış yön ve ışık sonuçları test videolarından. NMS ve eşik denemeleri doğrulama videolarında, hız ve işlem hızı ölçümleri bu kameranın eğitim videolarında.*

## Nasıl çalışıyor

1. **Tespit:** UA-DETRAC üzerinde ince ayar yaptığım YOLO11n her karede araçları buluyor (otomobil, otobüs, kamyonet, diğer).
2. **Takip:** BoT-SORT her araca bir kimlik veriyor (ByteTrack de seçilebiliyor). Sınıf kareden kareye oynayabildiği için her izin çoğunluk sınıfını kullanıyorum.
3. **Kamera kayması:** Direğe takılı kamera rüzgârda ya da elde titreyince sabit çizdiğim çizgiler ve kalibrasyon kayıyor. Her kareyi ilk kareyle faz korelasyonu (`cv2.phaseCorrelate`) ile karşılaştırıp kaymayı ölçüyorum ve araç noktalarını geri kaydırıyorum.
4. **Sayım:** Aracın alt orta noktası çizgiyi kestiğinde, her iz bir kere ve yönüyle sayılıyor.
5. **Hız:** Yol üzerinde ölçüsünü bildiğim 4 noktadan homografi çıkarıyorum. Aracın alt orta noktasını metre cinsine çevirip 0,6 saniyelik pencerede doğru uyduruyorum, izin hızı bu ölçümlerin ortancası.
6. **Yanlış yön:** Şerit poligonları ve izin verilen yön elle veriliyor, ya da normal akıştan 40 piksellik ızgarada yön haritası öğreniliyor. Araç arka arkaya 6 ölçümde ters yönde giderse alarm.
7. **Kırmızı ışık:** Işığın kutusu elle veriliyor, rengi HSV eşikleriyle okunuyor. Kamera titrediği için kutuyu şablon eşleştirmeyle takip ediyorum. Işık kırmızıyken durma çizgisini geçen araç ihlal.
8. **Servis:** FastAPI videoyu alıp kuyruğa koyuyor, arka planda işliyor, sonuçları ve olayları SQLite'a yazıyor. Streamlit panosu sonuçları, grafikleri, işaretli videoyu ve ihlal görüntülerini gösteriyor.

## Veri

[UA-DETRAC](https://sites.google.com/view/daweidu/projects/ua-detrac): Pekin ve Tianjin'de 24 farklı yerde çekilmiş 100 video, 140.131 kare, 960x540, 25 fps. Her araç kare kare kutu ve iz kimliğiyle etiketli, sınıflar `car`, `bus`, `van`, `others`. Bazı bölgelerdeki araçlar etiketlenmemiş, bu bölgeler "yok sayılan bölge" olarak işaretli. Bu bölgeleri eğitimde griye boyadım, değerlendirmede de oradaki kutuları saymadım.

- Veri seti 60 eğitim ve 40 test videosu olarak geliyor. **Test videolarını sadece en sonda ölçüm için kullandım.**
- Doğrulama setini eğitimden ayırdım. Aynı yerden çekilmiş videolar birbirine çok benzediği için **yer bazında ayırdım**: doğrulamadaki 7 videonun çekildiği yerlerden eğitimde hiç video yok. Eğitimle test arasında da ortak yer var mı diye ORB eşleştirmesiyle baktım ve en benzer çiftleri gözle kontrol ettim, ortak yer bulamadım.
- Ardışık kareler neredeyse aynı olduğu için eğitimde **her 10. kareyi** aldım.

| Bölüm | Video | Kare | Kutu |
|---|---|---|---|
| Eğitim | 53 | 7.494 | 55.671 |
| Doğrulama | 7 | 738 | 3.574 |
| Test | 40 | 5.625 | 63.377 |

Takip ve sayım ölçümlerinde test videolarının bütün karelerini (56.340 kare) kullandım.

## Sonuçlar

### 1. Tespit

Eğitim: YOLO11n (COCO ağırlıklarından), 640 piksel, batch 16, en fazla 60 epoch, 15 epoch iyileşme olmazsa durma. En iyi sonuç 36. epoch'ta geldi, 51. epoch'ta durdu, eğitim 68 dakika sürdü (RTX 3050 Ti Laptop, 4 GB).

COCO modeli UA-DETRAC'ın sınıflarını bilmiyor (otomobil, otobüs ve kamyon var, "kamyonet" yok). Karşılaştırmayı adil yapmak için iki modeli de **sınıfsız**, yani sadece "araç" olarak ölçtüm. Ölçümü Ultralytics'ten bağımsız olarak pycocotools ile kendim yaptım (`degerlendir_tespit.py`). Test: 40 video, 5.625 kare, 63.377 kutu.

| Model | mAP50 | mAP50-95 | mAP75 | AP küçük | AP orta | AP büyük |
|---|---|---|---|---|---|---|
| COCO YOLO11n (ince ayarsız) | 0,841 | 0,561 | 0,645 | 0,124 | 0,524 | 0,722 |
| **İnce ayarlı YOLO11n** | **0,879** | **0,604** | **0,691** | **0,334** | **0,572** | **0,724** |

Hava durumuna göre (sınıfsız mAP50-95):

| Hava | Kare | COCO | İnce ayarlı |
|---|---|---|---|
| Güneşli | 1.199 | 0,580 | **0,689** |
| Bulutlu | 1.283 | 0,588 | **0,654** |
| Yağmurlu | 1.292 | 0,520 | **0,559** |
| Gece | 1.851 | **0,581** | 0,560 |

İnce ayarlı modelin sınıf bazında sonucu. Ultralytics'in kendi ölçümünü de yanına koydum, iki ölçüm arasında 0,04'ten büyük fark yok:

| Sınıf | Test kutusu | mAP50 | mAP50-95 | Ultralytics mAP50-95 |
|---|---|---|---|---|
| otomobil (car) | 51.625 | 0,856 | 0,592 | 0,604 |
| otobüs (bus) | 6.565 | 0,776 | 0,517 | 0,540 |
| kamyonet (van) | 3.558 | 0,462 | 0,352 | 0,390 |
| diğer (others) | 1.629 | 0,255 | 0,155 | 0,150 |
| ortalama | | 0,587 | 0,404 | 0,421 |

![eğitim grafiği](sonuclar/egitim_grafigi.png)

### 2. Takip

Test videolarının bütün karelerinde (40 video, 56.340 kare) takip yapıp TrackEval ile ölçtüm. Yok sayılan bölgelerdeki kutuları hem gerçek etiketlerden hem tahminlerden çıkardım.

| Model + takipçi | HOTA | DetA | AssA | MOTA | IDF1 | Kimlik değişimi | Yanlış pozitif | Kaçan |
|---|---|---|---|---|---|---|---|---|
| COCO YOLO11n + ByteTrack | 66,02 | 62,84 | 69,94 | **72,74** | 77,86 | 1.299 | **46.871** | **123.025** |
| İnce ayarlı + ByteTrack | 66,19 | 61,63 | 71,69 | 69,54 | 78,24 | 1.172 | 59.622 | 130.486 |
| **İnce ayarlı + BoT-SORT** | **68,06** | **63,32** | **73,74** | 71,32 | **79,47** | **1.052** | 55.754 | 123.296 |

Aynı modelle BoT-SORT bütün ölçülerde ByteTrack'ten iyi çıktı. COCO modeli + ByteTrack ise MOTA, yanlış pozitif ve kaçan araçta hâlâ önde, bunu aşağıda "Çıkardığım sonuçlar"da tartıştım. BoT-SORT'u varsayılan yapmadan önce doğrulama videolarında da baktım, orada da önde: HOTA 64,24'e karşı 68,55, IDF1 80,44'e karşı 82,37. API ve komut satırı artık BoT-SORT kullanıyor.

BoT-SORT kamera hareketini telafi ediyor (kareler arasındaki optik akıştan kamera kaymasını tahmin ediyor), farkın buradan geldiğini düşünmüştüm. Videoları XML'deki kamera durumuna göre ayırıp baktım (`takip_kamera_durumu.py`, video başına HOTA'nın ortalaması):

| | Video | Kare | COCO + ByteTrack | İnce ayarlı + ByteTrack | İnce ayarlı + BoT-SORT |
|---|---|---|---|---|---|
| Sabit kamera | 31 | 41.570 | 68,93 | 68,22 | **70,28** |
| Titreyen kamera | 9 | 14.770 | 59,51 | 57,98 | **60,58** |

BoT-SORT'un kazancı titreyen kamerada biraz daha büyük (+2,6) ama sabit kamerada da neredeyse aynı (+2,1). Bunu doğrudan denemek için BoT-SORT'u kamera telafisi kapalıyken (`izleyiciler/botsort_kamerasiz.yaml`) bütün test videolarında yeniden çalıştırdım:

| Test, ince ayarlı + BoT-SORT | HOTA | IDF1 | Kimlik değişimi | Titreyen kamerada HOTA |
|---|---|---|---|---|
| kamera telafisi açık (varsayılan) | 68,06 | 79,47 | 1.052 | 60,58 |
| kamera telafisi kapalı | 68,05 | 79,38 | 1.065 | 60,58 |

Fark yok, doğrulama videolarında da yoktu (HOTA 68,55 ve 68,55). Yani BoT-SORT'un ByteTrack'e üstünlüğü kamera telafisinden gelmiyor. Geriye iki takipçinin farklı kalan kısımları kalıyor: Kalman filtresinin durumu (BoT-SORT kutunun genişliğini ve yüksekliğini ayrı izliyor) ve eşleştirme ayrıntıları. Bunları ayrıca denemedim. Sayım, hız ve yanlış yön kuralları zaten takipçinin değil, kendi faz korelasyonu düzeltmemin koordinatlarını kullanıyor.

**NMS ayarı.** İlk ölçümde NMS'i Ultralytics'in varsayılanı gibi sınıf bazında bırakmıştım. Aynı araca hem "otomobil" hem "kamyonet" kutusu gelince ikisi de hayatta kalıyor ve takipçi iki ayrı iz açıyordu. Sınıflar birbirini dışladığı için NMS'i sınıfsız yaptım. Bu kararı test setine bakmadan, doğrulama videolarında verdim:

| Doğrulama (7 video, 8.040 kare) | HOTA | MOTA | IDF1 | Kimlik değişimi | Yanlış pozitif |
|---|---|---|---|---|---|
| sınıf bazında NMS | 63,29 | 61,98 | 78,95 | 55 | 4.789 |
| **sınıfsız NMS** | **64,24** | **63,90** | **80,44** | **22** | **4.181** |

Testte de aynı yönde etki etti: ince ayarlı modelde HOTA 65,24'ten 66,19'a, IDF1 76,72'den 78,24'e çıktı, kimlik değişimi 1.537'den 1.172'ye indi.

**Takip eşiği.** İnce ayarlı model COCO modelinden daha çok yanlış pozitif üretiyor. Bu yüzden BoT-SORT'un iz açma ve ilk eşleşme eşiğini (varsayılan 0,25) yükseltmeyi doğrulama videolarında denedim (ayarlar `izleyiciler/` klasöründe):

| Doğrulama, BoT-SORT | HOTA | MOTA | IDF1 | Kimlik değişimi | Yanlış pozitif | Kaçan | Video başına sayım hatası |
|---|---|---|---|---|---|---|---|
| **eşik 0,25 (varsayılan)** | **68,55** | 67,27 | **82,37** | 16 | 3.708 | **7.684** | **2,0** |
| eşik 0,35 | 68,40 | 67,13 | 82,21 | 14 | 3.573 | 7.869 | 2,14 |
| eşik 0,45 | 68,41 | **67,65** | 82,29 | **8** | 3.065 | 8.202 | 3,0 |
| eşik 0,55 | 68,00 | 67,48 | 81,99 | **8** | **2.626** | 8.701 | 3,43 |

Eşik yükseldikçe yanlış pozitif azalıyor ama kaçan araç da artıyor. HOTA iyileşmiyor, sayım kötüleşiyor. Bu yüzden varsayılanı değiştirmedim ve test videolarında denemedim.

### 3. Sayım

Her test videosuna trafiğe dik bir sayım çizgisi koydum. Yerini gerçek izlerin en çok geçtiği konuma göre otomatik seçtim. Aynı kurallı sayımı gerçek etiketlerin izleriyle ve sistemin izleriyle ayrı ayrı yapıp karşılaştırdım.

| Model | Gerçek | Sayılan | Toplam fark | Video başına ortalama mutlak hata | Video başına ortalama hata (%) |
|---|---|---|---|---|---|
| COCO YOLO11n + ByteTrack | 1.647 | 1.599 | -%2,9 | **4,05** | **%12,0** |
| İnce ayarlı + ByteTrack | 1.647 | 1.628 | -%1,2 | 4,38 | %13,9 |
| İnce ayarlı + BoT-SORT | 1.647 | 1.627 | -%1,2 | 4,35 | %13,8 |

Sınıf bazında sayım (40 video toplamı):

| Sınıf | Gerçek | COCO + ByteTrack | İnce ayarlı + ByteTrack | İnce ayarlı + BoT-SORT |
|---|---|---|---|---|
| otomobil | 1.404 | 1.418 | 1.428 | 1.431 |
| otobüs | 135 | 151 | 127 | 125 |
| kamyonet | 91 | 30 (COCO'nun "truck" sınıfı) | 63 | 61 |
| diğer | 17 | yok | 10 | 10 |


### 4. Hız

UA-DETRAC'ta gerçek hız bilgisi yok (radar ya da GPS yok). Bu yüzden hız için **mutlak doğruluğu ölçemedim**, sadece tutarlılığı kontrol edebildim.

**Kalibrasyon.** MVI_20032'de sağdaki ilk şeridi kullandım: şerit genişliği 3,75 m, uzunluk 30 m. 30 metreyi kesikli şerit çizgisinden çıkardım ve Çin standardındaki "6 m çizgi + 9 m boşluk" düzenini varsaydım. Bu bir varsayım: çizgiler 2 + 4 m düzenindeyse bütün hızların 0,4 ile çarpılması gerekir, görüntüden ikisini ayıramadım. Aşağıdaki kuş bakışı görüntüde şerit çizgileri paralel ve düz çıkıyor, yani perspektif düzeltmesi tutarlı görünüyor.

![hız kalibrasyonu](sonuclar/hiz_kalibrasyonu.jpg)

**Kamera kayması.** Kamera bu videolarda yukarı aşağı oynuyor. MVI_20032, 20033, 20034 ve 20035 aynı kameradan art arda çekilmiş, kayma 20032'nin ilk karesine göre 57 piksele kadar çıkıyor. Kaymayı her karede ölçüp düzelttiğim için aynı kalibrasyonu dört videoda da kullanabildim.

**Ne kontrol ettim:**

| Kontrol | Sonuç |
|---|---|
| Gerçek etiket kutularıyla ölçülen iz | 120 |
| Ortanca hız (gerçek kutularla) | 43,2 km/sa (çeyrekler 34,4 ve 51,7) |
| Aynı aracın bölgenin uzak yarısındaki hızı / yakın yarısındaki hızı | ortanca 1,01 (çeyrekler 0,94 ve 1,06), 109 iz |
| Modelin izleriyle (BoT-SORT) ölçülen hız ile gerçek kutularla ölçülen hızın farkı (aynı araç) | 121 eşleşen iz, ortalama mutlak fark 0,79 km/sa, izlerin %90'ında 1,49 km/sa'ten az |

Son satır kalibrasyonun doğruluğunu değil, tespit ve takipteki oynamanın hıza ne kadar yansıdığını ölçüyor. **Bu dört video eğitim setinden** (denediğim üç test videosunda şerit çizgileri kalibrasyon için yeterince net değildi, aşağıda "Yaptığım hatalar"da yazdım), yani model bu videoların her 10. karesini eğitimde gördü. Bu fark bu yüzden iyimser.

Uzak / yakın oranının 1'e yakın olması perspektif düzeltmesinin tutarlı olduğunu gösteriyor: kalibrasyon yanlış olsaydı uzaktaki araçlar sistematik olarak daha hızlı ya da daha yavaş çıkardı. İlk denemede sadece MVI_20032'yi (6 iz) kullanmıştım ve oran 1,08 çıkmıştı. Aynı kameranın dört videosunu ekleyince 1,01'e indi, yani ilk sapma büyük ihtimalle az örnekten geliyordu.

### 5. Yanlış yön

UA-DETRAC'ta yanlış yönde giden araç yok, bu yüzden testi şöyle kurdum (`yanlis_yon_testi.py`, ince ayarlı model + BoT-SORT):

1. Her test videosunun **ilk yarısındaki** normal akıştan 40 piksellik ızgarada yön haritası öğreniliyor. Bir hücre, en az 4 farklı iz geçmişse ve izlerin yönü tutarlıysa haritaya giriyor. İki yönlü akış olan hücreler alınmıyor.
2. **Yanlış alarm:** ikinci yarıyı normal oynatıp kaç aracın yanlışlıkla alarm aldığına bakıyorum.
3. **Yakalama:** ikinci yarıyı **tersten oynatıp** yeniden takip ediyorum. Bu durumda her araç ters yönde gidiyor, kaçının yakalandığına bakıyorum.

Sadece haritalı hücrelerde en az 6 kontrolü olan izleri sayıyorum, yoksa kural o araç için hiç çalışmamış oluyor.

| | İz | Alarm | Oran |
|---|---|---|---|
| Normal akış (yanlış alarm) | 840 | 87 | %10,36 |
| Ters akış (yakalama) | 839 | 747 | %89,03 |

Yanlış alarmların 61'i üç kavşak videosundan geliyor (MVI_39361, 40892, 40853). Alarm görüntülerinden bir kısmına baktım: ışık yeşile dönünce harekete geçen ya da dönüş yapan araçlar. Haritayı videonun ilk yarısından öğrendiğim için o sırada kırmızı olan yönün hareketi haritada yok, sonradan yasal olarak o yöne giden araç "ters" sayılıyor. Bu üç videoyu çıkarınca yanlış alarm %3,62'ye (718 izde 26) iner, yakalama %96,21'e (713 izde 686) çıkar. Kalan alarmların bir kısmı da kavşaklardan (MVI_40901, 40903, 40905'te kavşağı yatay geçen araçlar). Üç gece videosunda (MVI_40772, 40773, 40774) tutarlı yönlü hiç hücre çıkmadı, kural orada hiç çalışmadı. Sonuç: öğrenilen harita tek yönlü akan yolda işe yarıyor, kavşakta ya bütün ışık evrelerini kapsayacak kadar uzun süre öğrenmek ya da şeritleri elle çizmek gerekiyor.

Aynı testi ByteTrack ile de çalıştırdım (`sonuclar/yanlis_yon_bytetrack.json`): yanlış alarm %10,75, yakalama %88,6.

### 6. Kırmızı ışık

UA-DETRAC'ta hangi şeridi yönettiği belli bir trafik ışığı ve kırmızıda geçen araç yok. Bu yüzden kuralın iki parçasını ayrı ayrı test ettim:

- **Işık rengini okuma** gerçek videoda: MVI_39361'de görünen trafik ışığının 50 karede bir rengini elle etiketledim (41 kare, 27 kırmızı, 14 yeşil). Okuyucu **41 karenin 41'inde doğru**. Bu videoda kamera ilk kareye göre yatayda -1 ile 43, dikeyde -34 ile 9 piksel arasında kayıyor. Işık kutusunu şablon eşleştirmeyle takip ettiğim için kaybolmuyor. Işık 1340. kare civarında kırmızıdan yeşile dönüyor.
- **Kural** (ışık kırmızıyken durma çizgisini geçme) sentetik izlerle birim testlerinde: kırmızıda geçen araç ihlal, yeşilde geçen ve ters yönden gelen araç ihlal değil. Gerçek bir ihlal üzerinde ölçemedim.

![ışık okuma](sonuclar/isik_okuma.jpg)

### 7. Servis ve işlem hızı

Panoda video yükleniyor, sahne ayarı seçiliyor ya da JSON olarak yapıştırılıyor, analiz API'de arka planda çalışıyor. Sonuçta sayım, sınıf ve hız grafikleri, işaretli video ve ihlal görüntüleri çıkıyor.

![pano](sonuclar/pano.jpg)

Yanlış yön uyarısını panoda göstermek için örnek klibi tersten oynattım (sahne ayarındaki noktaları da klibin ilk karesine göre kaydırdım). 66 izden 22'si yanlış yön ihlali aldı. Ters oynatmada her araç ters gidiyor, ama kural sadece şerit poligonunun içinde ve arka arkaya 6 ölçümde ters giden araca alarm veriyor. Kısa görünen ya da şerit dışında kalan araçlar alarm almıyor. Ekran görüntüsü: [sonuclar/pano_yanlis_yon.jpg](sonuclar/pano_yanlis_yon.jpg).

Uçtan uca işlem hızı (video okuma, tespit, takip, kurallar, çizim ve video yazma dahil), MVI_20035'in 800 karesi:

| Cihaz | Takipçi | kare/sn |
|---|---|---|
| RTX 3050 Ti Laptop (4 GB) | BoT-SORT | 29,0 (üç çalıştırma: 29,6 / 28,9 / 29,0) |
| RTX 3050 Ti Laptop (4 GB) | ByteTrack | 33,8 |
| Ryzen 7 6800H (işlemci) | BoT-SORT | 21,9 |

Video 25 fps, yani ekran kartıyla gerçek zamandan biraz hızlı. Ekran kartıyla işlemci arasındaki fark küçük, çünkü işin büyük kısmı model dışında ve işlemcide çalışıyor. BoT-SORT, ByteTrack'e göre kare başına yaklaşık 5 ms daha uzun sürüyor. Docker imajı işlemci sürümüyle kuruluyor, yani Docker'da işlemci satırındaki hıza yakın bir hız beklerim (Docker'da ölçmedim).

## Çıkardığım sonuçlar

- **mAP'deki iyileşme takibe aynen yansımadı.** İnce ayar sınıfsız mAP50-95'i 0,561'den 0,604'e çıkardı, ama aynı takipçiyle (ByteTrack) HOTA sadece 66,02'den 66,19'a çıktı, MOTA ise 72,74'ten 69,54'e düştü. mAP bütün güven eşiklerini kapsıyor, takipçi ise tek bir eşikte çalışıyor. İnce ayarlı model bu eşikte daha çok yanlış pozitif üretiyor (59.622'ye karşı 46.871). Eşiği yükseltmeyi doğrulama videolarında denedim, yanlış pozitif azaldı ama kaçan araç arttı ve HOTA iyileşmedi.
- **Takipte en büyük farkı takipçi yaptı.** Aynı modelle BoT-SORT, ByteTrack'e göre HOTA'yı 66,19'dan 68,06'ya çıkardı, kimlik değişimini 1.172'den 1.052'ye indirdi. Bunu kamera telafisine bağlıyordum, ama telafiyi kapatınca sonuç değişmedi. Kazancın tam olarak nereden geldiğini bilmiyorum.
- **Titreyen kamera takibi en çok zorlayan durum.** 9 titreyen kamera videosunda video başına HOTA ortalaması 60,58, 31 sabit kamera videosunda 70,28 (ikisi de BoT-SORT).
- **İnce ayarın en çok işe yaradığı yer küçük araçlar** (AP 0,124'ten 0,334'e). Bu videolarda araçların çoğu uzakta ve küçük, COCO modeli bunları kaçırıyor.
- **Gece videolarında ince ayar sonucu kötüleştirdi** (mAP50-95 0,581'den 0,560'a). Düşüşün çoğu aynı yerde çekilmiş üç videodan geliyor: MVI_40761'de 0,366'dan 0,215'e, 40762'de 0,466'dan 0,362'ye, 40763'te 0,412'den 0,378'e (`gece_analizi.py`). Diğer bazı gece videolarında (40742, 40743, 40771, 40772) iyileşme var. Eğitimde gece verisi az değildi (7.494 eğitim karesinin 1.858'i gece), sebebini bulamadım. Sayımda da etkisi görülüyor: gece videolarında gerçek 515 aracın ince ayarlı modelle 469'u (BoT-SORT), COCO modeliyle 494'ü sayıldı.
- **Sayım toplamda iyi, video başına daha kötü.** 40 videonun toplamında fark %1,2, ama video başına ortalama 4,35 araç (%13,8) hata var (BoT-SORT). Fazla ve eksik saymalar toplamda birbirini götürüyor. Tek bir videonun sayımına bakan biri için gerçek hata payı toplamdaki değil, video başına olan.
- **Sınıf bazında sayım ince ayarla anlam kazandı.** COCO modelinde "kamyonet" yok, en yakını "truck". Gerçekte 91 kamyonet var, COCO modeli 30 "truck" saydı, ince ayarlı model 61 kamyonet (BoT-SORT). Otobüste ikisi de şaşıyor: gerçek 135, COCO 151, ince ayarlı 125.
- **Doğrulama seti zayıf halkaydı.** Yer bazında ayırınca doğrulamaya sadece alacakaranlık, gece ve yağmur videoları düştü. Doğrulama kaybı eğitim boyunca neredeyse hiç düşmedi ve en iyi epoch (36) gürültülü bir tepe gibi duruyor. Buna rağmen test sonucu güneşli, bulutlu ve yağmurlu videolarda tutarlı bir iyileşme gösteriyor.

## Yaptığım hatalar

- **Işık okuma ilk sürümde yanıltıcı bir %97,6 verdi.** Işık kutusunu takip ederken şablonun içine alttaki trafik de giriyordu, takip bir noktada ışıktan koptu. Değerlendirmede "son bilinen renk"i kullandığım için kopma sonuca yansımadı. İkinci denemede şablonun üstüne pay bıraktım, kamera yukarı kayınca şablon kadrajdan çıktı ve takip aşağı kaydı. Sonunda payı yatayda geniş, dikeyde ince yaptım, değerlendirmeyi her karedeki anlık okumayla yaptım ve 41 karenin görüntüsüne tek tek baktım. Doğru sonuç 41/41.
- **Takibi ilk önce sınıf bazında NMS ile ölçtüm.** Yukarıda yazdığım gibi aynı araca iki sınıftan kutu gelince çift iz açılıyordu. Doğrulama videolarında sınıfsız NMS'i seçip test ölçümlerini yeniden yaptım. Eski sonuçlar `sonuclar/*_sinif_nms.json` dosyalarında.
- **COCO tabanını ilk önce `half=True` ile ölçmüştüm.** Ultralytics bu parametrenin artık kullanılmadığını söylüyordu. Kaldırıp, sınıfsız ölçümde NMS'i de sınıfsız yaparak yeniden ölçtüm (mAP50 0,835'ten 0,841'e, mAP50-95 0,559'dan 0,561'e). Tablodaki sayılar yeni ölçüm.
- **Doğrulama videolarının üçünü gündüz sanıyordum.** MVI_39801, 39811 ve 39821 görüntüde alacakaranlık, XML'de "gece" olarak etiketli. Yani doğrulamada güneşli ya da bulutlu gündüz videosu yok (gündüz çekilen iki video da yağmurlu), bunu eğitimden sonra fark ettim.
- **Sayım çizgisini otomatik seçmek bir videoda kötü sonuç verdi.** MVI_39501'de çizgi, gerçek izlerin en çok geçtiği yer olarak görüntünün üst kısmına düştü. Orada araçlar küçük ve otobüslerin arkasında kalıyor, gerçek 22 aracın 9'u sayıldı (COCO modeliyle 7'si). Gerçek kullanımda çizgiyi elle, kameraya yakın bir yere koymak gerekir.
- **Video yazma kodu ilk kez API'yi denerken çalıştı ve hata verdi** (ffmpeg parametresinin adı yanlıştı). Birim testleri kuralları kontrol ediyordu, videoyu yazan kısmı değil.
- **Işık etiket dosyasını `sahneler/` klasörüne koymuştum**, pano onu da sahne ayarı sanıp listeledi. `etiketler/` klasörüne taşıdım.
- **Hız kalibrasyonu için önce başka videoları denedim** (MVI_39211, 39371, 39271). Şerit çizgileri parlama ya da bulanıklık yüzünden seçilemiyordu, kesikli çizgileri otomatik bulma denemem de tutmadı. Çizgileri net görünen MVI_20032'yi kullandım.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `detrac.py` | UA-DETRAC XML etiketlerini okuyor (izler, sınıflar, yok sayılan bölgeler) |
| `veri_hazirla.py` | XML'i YOLO formatına çeviriyor, her 10. kareyi alıyor, yok sayılan bölgeleri griye boyuyor, doğrulama videolarını ayırıyor |
| `egit.py` | YOLO11n ince ayarı, sonunda en iyi ağırlıkla doğrulama ve test |
| `degerlendir_tespit.py` | pycocotools ile bağımsız mAP (sınıf bazında ya da sınıfsız, hava durumuna göre) |
| `gece_analizi.py` | gece videolarında iki modelin video başına mAP'i |
| `takip_degerlendir.py` | test videolarında takip, TrackEval ile HOTA / MOTA / IDF1 ve çizgi sayımı hatası |
| `takip_kamera_durumu.py` | takip sonuçlarını sabit ve titreyen kameralar için ayrı ayrı veriyor |
| `izleyiciler/` | denediğim BoT-SORT ayarları (kamera telafisi kapalı, farklı eşikler) |
| `yanlis_yon_testi.py` | yön haritasını videonun ilk yarısından öğrenip ikinci yarıda yanlış alarmı, ters oynatmada yakalamayı ölçüyor |
| `isik_testi.py` | ışık rengi okumayı elle etiketlediğim 41 karede ölçüyor |
| `hiz_testi.py` | hız tahminini gerçek kutularla ve modelin izleriyle karşılaştırıyor |
| `analiz_et.py` | bir video ya da kare klasörünü komut satırından analiz ediyor |
| `trafik/` | sayım, hız, yanlış yön, kırmızı ışık, kamera kayması ve çizim modülleri |
| `api/main.py` | FastAPI servisi: video yükleme, iş kuyruğu, SQLite, sonuç ve olay uçları |
| `pano/app.py` | Streamlit panosu |
| `pano_ekran.py` | panonun ekran görüntüsünü Playwright ile alıyor (ayrıca `pip install playwright` ve `playwright install chromium` gerekiyor) |
| `gorseller.py` | README'deki ışık, hız kalibrasyonu, eğitim grafiği ve GIF görselleri |
| `sahneler/` | sahne ayarları (sayım çizgileri, şeritler, hız kalibrasyonu) |
| `etiketler/` | ışık okuma testi için elle etiketlediğim kareler |
| `ornek/ornek.mp4` | CI'da ve denemede kullanılan 10 saniyelik klip (UA-DETRAC MVI_20035) |
| `testler/` | kural modüllerinin birim testleri, API'de sahne JSON'u kontrolünün testi |
| `Dockerfile`, `docker-compose.yml` | API ve pano iki servis olarak |
| `.github/workflows/docker.yml` | birim testleri, imajı derleyip örnek klibi uçtan uca analiz eden CI |
| `sonuclar/` | ölçümlerin JSON çıktıları ve görseller |

## Çalıştırma

### Docker ile (API + pano)

```
docker compose up --build
```

API `http://localhost:8000` (`/docs` altında Swagger), pano `http://localhost:8501` adresinde açılıyor. İmaj işlemci sürümü PyTorch ile kuruluyor ve içinde COCO ağırlıkları (`yolo11n.pt`) var. Kendi eğittiğin ağırlığı kullanmak için `modeller/` klasörüne koyup `TRAFIK_MODEL=modeller/best.pt docker compose up` ile başlatabilirsin.

Docker'ı kendi bilgisayarımda denemedim (Windows'ta Docker kurulu değil). İmajın derlenip çalıştığını GitHub Actions doğruluyor: imajı derleyip iki servisi başlatıyor, örnek klibi API'ye gönderip analizin bitmesini bekliyor ve sonucu kontrol ediyor.

### API'yi doğrudan kullanmak

```
curl -F video=@ornek/ornek.mp4 -F "sahne=<sahneler/ornek.json" http://localhost:8000/analizler
curl http://localhost:8000/analizler/<id>
curl http://localhost:8000/analizler/<id>/sonuc
curl "http://localhost:8000/analizler/<id>/olaylar?tur=yanlis_yon"
curl -o analiz.mp4 http://localhost:8000/analizler/<id>/video
```

Sahne JSON'u isteğe bağlı. Verilmezse görüntünün %60 yüksekliğine yatay bir sayım çizgisi konuyor. Örnek sahne dosyası için `sahneler/ornek.json`'a bakabilirsin.

### Docker olmadan

```
pip install -r requirements.txt
uvicorn api.main:app --port 8000
streamlit run pano/app.py
python analiz_et.py --kaynak ornek/ornek.mp4 --sahne sahneler/ornek.json
```

### Eğitim ve ölçümler

Veri (yaklaşık 10 GB) resmi sayfadaki Google Drive bağlantılarından iniyor:

```
gdown "https://drive.google.com/uc?id=1fQC6CEWOeL9pnJ4ZdD7U2gromcnWDRgm"
gdown --folder "https://drive.google.com/drive/folders/1am_x3ywLJnABq4REtzbi0XTu5csFrp8v"
```

İnen zip dosyalarını şu düzende açmak gerekiyor (MAT etiketlerini kullanmadım):

```
D:/trafik_veri/
├── ham/
│   └── DETRAC-Images/MVI_20011/img00001.jpg, ...
└── indirilen/annos/xml/
    ├── DETRAC-Train-Annotations-XML/MVI_20011.xml, ...
    └── DETRAC-Test-Annotations-XML/MVI_39031.xml, ...
```

Betiklerde yollar `D:/trafik_veri` altında varsayılıyor, `--ham`, `--xml`, `--cikti` gibi argümanlarla değiştirilebiliyor. Komutlardaki `best.pt`, `egit.py`'nin eğitim sonunda yazdığı ağırlık (varsayılan yeri `D:/trafik_veri/modeller/yolo11n/weights/best.pt`).

```
python veri_hazirla.py
python egit.py
python degerlendir_tespit.py --model yolo11n.pt --sinifsiz --cikti sonuclar/tespit_coco_yolo11n.json
python degerlendir_tespit.py --model best.pt --sinifsiz --cikti sonuclar/tespit_yolo11n_ft_sinifsiz.json
python degerlendir_tespit.py --model best.pt --cikti sonuclar/tespit_yolo11n_ft.json
python gece_analizi.py --coco yolo11n.pt --ft best.pt
python takip_degerlendir.py --model best.pt --izleyici bytetrack.yaml --ad bytetrack_ft --kok D:/trafik_veri/takip --cikti sonuclar/takip_bytetrack.json
python takip_degerlendir.py --model best.pt --izleyici botsort.yaml --ad botsort_ft --kok D:/trafik_veri/takip_b --cikti sonuclar/takip_botsort.json
python takip_degerlendir.py --model yolo11n.pt --izleyici bytetrack.yaml --ad bytetrack_coco --kok D:/trafik_veri/takip_c --cikti sonuclar/takip_coco_bytetrack.json
python takip_degerlendir.py --model best.pt --izleyici izleyiciler/botsort_kamerasiz.yaml --ad botsort_kamerasiz --kok D:/trafik_veri/takip_k --cikti sonuclar/takip_botsort_kamerasiz.json
python takip_kamera_durumu.py
python yanlis_yon_testi.py --model best.pt --izler D:/trafik_veri/takip_b/izleyiciler/botsort_ft/data --cikti sonuclar/yanlis_yon.json
python hiz_testi.py --diziler MVI_20032,MVI_20033,MVI_20034,MVI_20035 --model best.pt
python isik_testi.py
python -m pytest testler
python analiz_et.py --kaynak <video> --sahne sahneler/ornek.json --model best.pt --cikti calisma/demo
python gorseller.py --ne isik,hiz,egitim
python gorseller.py --ne gif --video calisma/demo/analiz.mp4 --bas 10
```

Demo GIF'i MVI_20035'in ilk 800 karesinden yaptığım bir videoyla, işlem hızı ölçümünü de aynı videoyla yaptım (`sonuclar/islem_hizi.json`).

Eğitimi ekran kartıyla yapmak için PyTorch'un CUDA sürümü gerekiyor (`pip install torch --index-url https://download.pytorch.org/whl/cu128`).

## Lisans

Kod AGPL-3.0, çünkü Ultralytics AGPL-3.0 lisanslı.

UA-DETRAC'ın resmi sayfasında açık bir lisans metni bulamadım, sadece makaleye atıf isteniyor. Veriyi araştırma ve öğrenme amacıyla kullandım. Eğittiğim ağırlıkları bu yüzden repoya koymadım. `ornek/ornek.mp4` UA-DETRAC'tan alınmış 10 saniyelik bir parça, AGPL kapsamında değil, hakları veri setinin sahiplerine ait.

> L. Wen, D. Du, Z. Cai, Z. Lei, M.-C. Chang, H. Qi, J. Lim, M.-H. Yang, S. Lyu. UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking. *Computer Vision and Image Understanding*, 2020.
