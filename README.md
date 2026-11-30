# Görüntü Steganografi ve Steganaliz Karşılaştırması

**Selçuk Üniversitesi — Bilgisayar, Tezsiz Yüksek Lisans Dönem Projesi**

**Proje konusu:** Uzamsal ve Dönüşüm Tabanlı Görüntü Steganografi Yöntemlerinin Karşılaştırılması ve Steganaliz Direnci

## 1. Projenin amacı

Bu çalışma, görüntü steganografi yöntemlerini görsel kalite, veri gömme oranı, mesaj çıkarma başarısı, saldırılara karşı dayanıklılık ve istatistiksel tespit edilebilirlik bakımından karşılaştırır. Amaç yeni bir algoritma önermek değil, mevcut yaklaşımları ortak deney koşulları altında uygulamak ve nicel metriklerle değerlendirmektir.

### Uygulanan yöntemler

| Yöntem           | Alan    | Açıklama                                                          |
| ---------------- | ------- | ----------------------------------------------------------------- |
| Normal LSB       | Uzamsal | En düşük anlamlı bitlerin sıralı değiştirilmesi                   |
| Keyed LSB        | Uzamsal | Anahtara bağlı piksel konumları; ek varyant                       |
| DCT-QIM          | Dönüşüm | 8 × 8 bloklarda DCT katsayılarına kuantizasyon tabanlı veri gömme |
| Integer Haar DWT | Dönüşüm | LH ve HL dalgacık alt bantlarına veri gömme                       |

Ana yöntem karşılaştırması, JPEG ve Gaussian Noise deneyleri ile Chi-Square ve RS steganaliz deneyleri Normal LSB, DCT-QIM ve Integer Haar DWT üzerinde yapılmıştır. Keyed LSB yalnızca ayrı gömme/çıkarma ve temel kalite deneylerinde değerlendirilmiştir. Kullanılan sabit deney anahtarı gerçek bir kriptografik güvenlik garantisi sağlamaz.

## 2. Proje yapısı

```text
steganography-project/
├── data/
│   ├── original/BOSSbase/    # İlk 100 kaynak PGM görüntüsü ve lisans bildirimi
│   ├── stego/                # Üretilen stego görüntüleri (Git dışında)
│   └── attacked/             # Saldırı uygulanmış görüntüler (Git dışında)
├── experiments/              # Tek görüntü ve veri seti deneyleri
├── notebooks/                # Analiz, tablo ve grafikler
├── results/                  # Deney CSV dosyaları ve grafikler
├── src/
│   ├── steganography/        # Veri gömme algoritmaları
│   ├── extraction/           # Mesaj ve ham bit çıkarma
│   ├── metrics/              # Görüntü ve bit metrikleri
│   ├── robustness/           # JPEG ve Gaussian Noise
│   ├── steganalysis/         # Chi-Square, RS ve sınıflandırma
│   └── utils/                # Dosya yolları, mesaj üretimi, yardımcı fonksiyonlar
├── tests/                    # Birim testleri
├── requirements.txt
├── requirements-lock.txt     # Tam ortam kaydı
├── python-version.txt        # Deney ortamının Python sürümü
├── .gitattributes            # PGM dosyaları için binary ayarı
├── .gitignore
└── README.md
```

## 3. Kurulum

Komutları proje kök dizininden çalıştırın. Deneylerde kullanılan Python sürümünü `python --version` ile kaydedin. Python sürümü, işletim sistemi ve kütüphane sürümleri tekrarlanabilirlik açısından önemlidir. Aşağıdaki kurulum adımları Windows Git Bash içindir.

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python -m pip check
```

Linux/macOS üzerinde sanal ortam etkinleştirme komutu `source .venv/bin/activate` şeklindedir. Paket sürümleri mevcut Windows deney ortamından alınmıştır; farklı işletim sistemlerinde kurulum uyumluluğu ayrıca kontrol edilmelidir.

Tam deney ortamı kaydını mevcut, çalışan sanal ortamdan oluşturmak için:

```bash
python -m pip freeze > requirements-lock.txt
python --version > python-version.txt
```

Bu tam liste Windows'a özgü bağımlılıklar içerebilir. Mevcut çalışan ortamı yeniden kurmak gerekli değildir. Yeni bir ortamda kullanılacaksa uygun Python ve platform ile uyumluluğu kontrol edilmelidir.

## 4. Veri seti

BOSSbase veri setinden sayısal dosya adı sırasına göre ilk 100 gri seviye PGM görüntüsü (1.pgm–100.pgm) kullanılmıştır. Görüntüler 512 × 512 piksel ve 8 bit yoğunluk değerlerine sahiptir.

Deneylerin yeniden üretilebilmesi için kullanılan 100 kaynak görüntü proje deposuna dahil edilmek üzere hazırlanmıştır. Bu görüntüler depoda mevcutsa veri setini ayrıca indirmek gerekmez.

```text
data/original/BOSSbase/
├── 1.pgm
├── 2.pgm
├── ...
├── 100.pgm
└── LICENSE_NOTICE.txt
```

- Veri seti kaynağı: [BOSSbase – DDE, Binghamton University](https://dde.binghamton.edu/download/).
- Kullanım amacı: Akademik araştırma ve deneylerin tekrarlanabilirliği.
- Lisans bilgileri: [LICENSE_NOTICE.txt](data/original/BOSSbase/LICENSE_NOTICE.txt). Bu dosya bildirilen kullanım ve dağıtım koşullarını özetler; orijinal lisans metni yerine geçmez. Yeniden dağıtım öncesinde hak sahibinin geçerli lisans koşulları doğrulanmalıdır.

Yalnızca deneylerde kullanılan ilk 100 kaynak görüntü paylaşım kapsamındadır. Diğer BOSSbase görüntüleri, üretilen stego görüntüleri (`data/stego/`) ve saldırı uygulanmış görüntüler (`data/attacked/`) Git deposuna dahil edilmez. Deney kodları gerekli çıktı klasörlerini oluşturur. PGM dosyaları `.gitattributes` ile binary olarak tanımlanır ve satır sonu dönüşümüne tabi tutulmaz.

## 5. Deney tasarımı

| Parametre                       | Değer                                        |
| ------------------------------- | -------------------------------------------- |
| Kaynak görüntü sayısı           | 100                                          |
| Hedef payload oranları          | 0.1, 0.2, 0.4 bpp                            |
| Mesaj türü                      | Seed ile üretilen alfanümerik ASCII metin    |
| Mesaj seed formülü              | 42 + image_index × 100 + bpp_index           |
| Mesaj uzunluk başlığı           | 32 bit                                       |
| DCT kuantizasyon adımı          | 10.0                                         |
| JPEG kalite seviyeleri          | 99, 90, 70                                   |
| Gaussian Noise ortalaması       | 0                                            |
| Gaussian Noise sigma seviyeleri | 0.5, 1, 5                                    |
| Gürültü seed formülü            | 10000 + image_index                          |
| Steganaliz ayrımı               | 20 kalibrasyon / 80 test kaynak görüntüsü    |
| Ayrım seed değeri               | 42                                           |
| Eşik seçimi                     | ROC üzerinden Youden J                       |
| Kalibrasyon yöntemi             | Normal LSB, üç BPP seviyesi                  |
| Chi-Square analiz bölgeleri     | Görüntünün ilk %10, %20, %40 ve %100 pikseli |
| RS grup yapısı                  | Yatay, örtüşmeyen 4 piksel                   |
| RS maskeleri                    | (0, 1, 1, 0) ve (0, -1, -1, 0)               |

Mesajlar aynı kaynak görüntü ve hedef BPP için yöntemler arasında ortak üretilir. Gaussian Noise deneyinde aynı görüntüye ait standart normal örnekler yöntemler ve BPP seviyeleri arasında ortak seed ile üretilir. Chi-Square ve RS deneyleri aynı kaynak görüntü ayrımını kullanır. Eşikler her saldırı için kalibrasyon kümesinden ayrı ayrı belirlenir ve testte sabit tutulur.

## 6. Deneyleri çalıştırma

Mevcut sonuçlar korunacaksa deneyleri yeniden çalıştırmadan önce `results/` klasörünü yedekleyin. Deney komutları mevcut CSV dosyalarının ve üretilen görüntülerin üzerine yazabilir. Tam yeniden üretim için temiz çıktı klasörleri kullanın; eski stego görüntüleri başarısız gömme kayıtlarını maskeleyebilir.

### 6.1. Veri gömme ve temel metrikler

```bash
python -m experiments.run_lsb_sequential_keyed_dataset
python -m experiments.run_dct_dataset
python -m experiments.run_dwt_dataset
```

### 6.2. Dayanıklılık

Önce stego görüntülerinin üretilmiş olması gerekir.

```bash
python -m experiments.run_jpeg_robustness
python -m experiments.run_noise_robustness
```

### 6.3. Steganaliz

```bash
python -m experiments.run_chi_square_steganalysis
python -m experiments.run_rs_steganalysis
```

RS deneyi, Chi-Square deneyinde oluşturulan `dataset_split.csv` dosyasını kullanır. İki steganaliz yönteminin aynı kalibrasyon ve test görüntüleri üzerinde adil biçimde karşılaştırılabilmesi için veri seti ayrımı yeniden oluşturulmamıştır. Bu nedenle deneylerin çalıştırılma sırası korunmalıdır.

Ana deney için RS dosyasındaki `PILOT_MODE = False` ayarı kullanılmalıdır. Pilot deneylerin çıktıları ayrı `pilot/` klasörüne kaydedilir.

Kodda steganaliz çıktı klasörü `results/STEGANALYSIS/` olarak tanımlıdır. Mevcut Windows ortamında klasör adı `results/steganalysis/` biçiminde de görünebilir. Linux gibi büyük/küçük harfe duyarlı dosya sistemlerinde klasör adını kodla tutarlı hale getirin.

### 6.4. İsteğe bağlı tek görüntü deneyleri

```bash
python -m experiments.run_lsb_sequential_keyed
python -m experiments.run_dct
python -m experiments.run_dwt
```

Bu deneyler algoritmaları göstermek içindir. Tek örnekler üzerinde bir pgm dosyasını inceler.

## 7. Notebook'lar

```bash
python -m jupyter notebook
```

Sanal ortamın Python kernel'ini kullanın. Mevcut CSV dosyaları varsa analiz notebook'ları için ana deneyleri yeniden çalıştırmak gerekmez. Gömme/çıkarma gösterim notebook'ları veri setine veya tek görüntü deneylerine ihtiyaç duyabilir.

| Notebook                           | İçerik                                   |
| ---------------------------------- | ---------------------------------------- |
| `01_lsb_implementation.ipynb`      | Normal ve Keyed LSB                      |
| `02_dct_implementation.ipynb`      | DCT-QIM                                  |
| `03_dwt_implementation.ipynb`      | Integer Haar DWT                         |
| `04_metrics_analysis.ipynb`        | Temel metrik karşılaştırmaları           |
| `05_jpeg_robustness.ipynb`         | JPEG dayanıklılığı                       |
| `06_noise_robustness.ipynb`        | Gaussian Noise dayanıklılığı             |
| `07_chi_square_steganalysis.ipynb` | Chi-Square analizi                       |
| `08_rs_steganalysis.ipynb`         | RS analizi ve Chi-Square karşılaştırması |
| `09_final_comparison.ipynb`        | Genel karşılaştırma                      |

Son notebook mevcut deney CSV'lerini okuyarak `results/FINAL_COMPARISON/tables/` altında 6 tablo ve `results/graphs/FINAL_COMPARISON/` altında 12 grafik üretir. Kaynak deney CSV'lerini değiştirmez.

## 8. Değerlendirme metrikleri

| Metrik                    | Açıklama                                                                          |
| ------------------------- | --------------------------------------------------------------------------------- |
| MSE                       | Piksel farklarının karelerinin ortalaması; düşük olması tercih edilir.            |
| PSNR                      | Piksel düzeyindeki bozulmanın dB cinsinden ölçümü; yüksek olması tercih edilir.   |
| SSIM                      | Yapısal benzerlik; 1'e yakın olması tercih edilir.                                |
| Payload BPP               | Mesaj bitlerinin piksel sayısına oranı.                                           |
| Actual Embedding BPP      | 32 bit başlık dahil hedeflenen toplam gömme oranı.                                |
| Exact Success Rate        | Mesajın tamamının hatasız çıkarıldığı deneylerin oranı.                           |
| Raw BER                   | Bilinen mesaj uzunluğu ile çıkarılan payload bitlerinin hata oranı; başlık hariç. |
| Accuracy / Precision / F1 | Steganaliz sınıflandırma performansı.                                             |
| TPR / FPR                 | Stego tespit oranı / doğal görüntülerde yanlış alarm oranı.                       |
| ROC-AUC                   | Eşikten bağımsız sıralama temelli ayırt edicilik.                                 |

Temel gömme ve çıkarma deneylerinde mesaj çıkarma işleminin başarısız olduğu durumlarda BER = 1 değeri bir başarısızlık cezası olarak atanır.

İlk JPEG dayanıklılık deneylerinde, mesaj çıkarma işleminin başarısız olması nedeniyle BER değerlerinin 1 olarak raporlanması, yöntemlerin gerçek bit düzeyindeki dayanıklılıklarının karşılaştırılmasını zorlaştırmıştır. Mesaj uzunluğunu taşıyan 32 bitlik başlığın (header) bozulması durumunda, mesajın veri kısmı (payload) kısmen veya tamamen korunmuş olsa bile normal mesaj çıkarma işlemi başarısız olabilmektedir.

Bu nedenle dayanıklılık deneylerinin değerlendirme mekanizması yeniden düzenlenmiş ve başlıktan bağımsız ham bit çıkarma (Raw Bit Extraction) yaklaşımı eklenmiştir. Mesajın deney öncesinde bilinen gerçek uzunluğu kullanılarak payload bitleri çıkarılmış ve gerçek bit hata oranı (Raw BER) hesaplanmıştır. Aynı yaklaşım Gaussian Noise deneylerinde de kullanılmıştır.

Farklı uzunluktaki bit dizileri karşılaştırılırken ortak bölümdeki hatalı bitlerin yanı sıra eksik veya fazla bitler de hata olarak değerlendirilir. Toplam hata sayısı, uzun olan bit dizisinin uzunluğuna bölünür.

Sonuç olarak dayanıklılık deneylerinde iki ayrı metrik raporlanmaktadır:

- **Raw BER:** Başlıktan bağımsız olarak payload bitlerinin ne ölçüde korunduğunu gösterir.
- **Exact Success Rate:** Normal başlık tabanlı çıkarma işlemiyle mesajın eksiksiz ve hatasız elde edilme oranını gösterir.

Raw BER hesaplamasında mesaj uzunluğunun önceden bilinmesi, deneysel değerlendirme amacıyla kullanılan bir koşuldur. Gerçek kullanımda alıcının mesaj uzunluğunu önceden bildiği varsayılmamaktadır.

## 9. Ana sonuçlar

Aşağıdaki steganaliz değerleri, üç hedef BPP seviyesinin eşit ağırlıklı aritmetik ortalamalarıdır (yuvarlanmış).

| Yöntem           | Saldırısız başarı | Chi-Square ROC-AUC | RS ROC-AUC |
| ---------------- | ----------------: | -----------------: | ---------: |
| Normal LSB       |              %100 |             0.8216 |     0.9961 |
| DCT-QIM          |            %99.67 |             0.7139 |     0.5592 |
| Integer Haar DWT |              %100 |             0.5335 |     0.5108 |

- Normal LSB, MSE, PSNR ve SSIM açısından en iyi görsel kaliteyi göstermiştir ancak uygulanan istatistiksel saldırılarda en kolay tespit edilen yöntemdir.
- DCT-QIM, JPEG Q99/Q90 ve düşük Gaussian Noise seviyelerinde Raw BER açısından daha dayanıklı sonuçlar vermiştir. Ağır bozulmalarda üç yöntemin de mesaj çıkarma performansı ciddi şekilde düşmüştür.
- DWT, incelenen iki steganaliz skorunda genel olarak rastgele sıralamaya yakın AUC değerleri vermiştir. Bu, tüm steganaliz yöntemlerine karşı güvenlik garantisi değildir.
- DCT'de 83.pgm görüntüsü 0.4 bpp seviyesinde gömme başarısızlığı göstermiştir. Bu kayıt saldırısız başarı hesabına dahil edilir; ilgili eksik stego çifti dayanıklılık ve steganaliz değerlendirmelerinde ayrı ele alınır.

Ayrıntılı sayısal değerler için deney CSV dosyaları ve `09_final_comparison.ipynb` çıktıları esas alınmalıdır.

## 10. Bilimsel sınırlılıklar

- BOSSbase'in ilk 100 görüntüsü ile sınırlı çalışma, başka veri setleri için genelleme garantisi vermez.
- Chi-Square tespit skoru birden çok önceden tanımlanmış görüntü bölgesindeki p-değerlerinin maksimumudur; birleşik, kalibre edilmiş bir hipotez testi p-değeri değildir.
- RS sınıflandırması, pozitif ve negatif maskelerle elde edilen R/S grup oranlarının mutlak simetri farklarından türetilen skoru kullanır. Klasik RS payload tahmini ayrı bir hesaplamadır ve sıralı LSB ile alfanümerik bit dağılımı nedeniyle sapmalar gösterebilir. DCT/DWT için gerçek payload tahmini olarak yorumlanmaz.
- Eşikler Normal LSB üzerinde kalibre edilmiştir. Dönüşüm tabanlı yöntemler için ayrı optimize edilmemiştir. Pilot görüntüler ana ayrımın alt kümesidir.
- Raw BER, gerçek mesaj uzunluğu önceden bilinen bir değerlendirmedir. Exact Success Rate ise normal başlık tabanlı mesaj çıkarımını ölçer. JPEG ve Noise deneylerinde saldırı öncesi payload BER ve normal mesaj çıkarımı doğrulanır; baseline başarısızlıkları ayrı kaydedilir. Dayanıklılık özetlerinde tamamlanmış geçerli saldırı deneyleri esas alınır.
- Orijinal dataset özetleri görsel metriklerde farklı geçerlilik filtreleri kullanır. Genel karşılaştırmada görsel kalite için ortak başarılı görüntüler, dayanıklılık için ortak tamamlanmış deneyler kullanılır. Saldırısız başarı tüm denemeleri kapsar. Steganaliz özetleri kendi eşleştirilmiş test kümelerini korur (DCT 0.4 bpp için 79, diğer kombinasyonlarda 80 çift).
- Genel tablo farklı BPP ve saldırı seviyelerinin eşit ağırlıklı betimsel ortalamalarını verir; tek bir evrensel güvenlik skoru değildir. İstatistiksel anlamlılık testi uygulanmamıştır.

## 11. Testler ve tekrarlanabilirlik

```bash
python -m pytest tests/ -q
```

Refactoring sonrasında mevcut yerel ortamda bildirilen sonuç:

```text
184 passed
```

Testler algoritma davranışı, çıkarım, metrikler, dayanıklılık, steganaliz ve ortak yardımcı fonksiyonları kapsar. Birim testlerinin başarılı olması tüm deney CSV'lerinin refactoring öncesiyle eşit olduğunu tek başına kanıtlamaz. Gerçek görüntüler üzerindeki regresyon karşılaştırmasında 20/20 CSV dosyasının önceki sütunları belirlenen toleranslarla eşleşmiştir.

## 12. Teslim ve kullanım

Kod, deney parametreleri, bağımlılık kayıtları, testler, notebook'lar, deney tabloları ve grafikler projenin tekrarlanabilirlik materyalleridir. Dönem projesi raporunda ilgili akademik kaynaklar ve veri seti ayrıca kaynaklandırılmalıdır.

## 13. Deney güvenilirliği güncellemesi

JPEG ve Noise saldırı öncesi ham bit ve eksiksiz mesaj doğrulamasını ortak fonksiyonla yapar. JPEG CSV şemasında baseline ve tamamlanan deney sayısı alanları vardır. Veri seti gömme deneyleri başlarken yalnızca hedeflenen eski stego dosyaları temizlenir; normal çıkarımı doğrulanmış stego görüntüleri kaydedilir.

Mevcut sonuçları koruyarak temiz bir ortamda doğrulama:

```bash
python -m experiments.run_clean_regression --output ../steg-regression-01
```

Bu komut yeni bir dizinde ilk 100 kaynak görüntüyü ve kodları kopyalar, testleri ve ana deneyleri çalıştırır ve 20 deney CSV'sini karşılaştırır. Sayısal tolerans rtol=1e-10, atol=1e-12'dir; eski alanlarda fark otomatik kabul edilmez. JPEG'e eklenen alanlar ayrıca listelenir. Orijinal sonuçlar değiştirilmez.

DWT sınır ön işleminin tek başına etkisini ölçmek için:

```bash
python -m experiments.run_dwt_preprocessing_audit
```

Ön işlem MSE'si ile gömme MSE'sinin toplamı nihai MSE'ye eşit olmak zorunda değildir.

### Doğrulama sonuçları

- Yerel birim testleri: 184/184 başarılı (önceki 172 test ve 12 yeni test).
- Temiz çalışma dizininde ana deneyler: 20/20 CSV karşılaştırması başarılı (önceki sütunlar, belirtilen sayısal toleranslar dahilinde). Regresyon mevcut Python ortamını kullanır; bağımsız bir sanal ortam kurulumu veya görüntü/grafik dosyalarının birebir karşılaştırması değildir.
- JPEG: 2700 planlanan deney satırının 2697'si tamamlanmıştır. Tamamlanan satırların tamamında saldırı öncesi raw BER sıfırdır ve mesaj doğru çıkarılmıştır. Saldırı sonrasında 188 eksiksiz çıkarım, 2509 eksiksiz çıkarım başarısızlığı, 3 eksik stego kaydı vardır. Baseline veya deney çalışma hatası kaydedilmemiştir.
- DWT ön işlemi: 100 görüntünün 93'ü etkilenmiştir. Ortalama MSE 0.087383, ortalama SSIM 0.999927 ve medyan PSNR 73.93 dB'dir. Değişmeyen 7 görüntüde PSNR sonsuzdur; bu nedenle tüm PSNR değerlerinin sonlu ortalama ve standart sapması raporlanmaz.
- Tam regresyondan sonra iki yardımcı deney betiğinin okunabilirliği düzenlenmiştir. Kullanıcı birim testlerinin ve DWT ön işlem karşılaştırmasının başarılı olduğunu bildirmiştir; son düzenlemeden sonra tam regresyon tekrar çalıştırılmamıştır.

Mevcut ana deneylerin sayısal sonuçları ve grafiklerinin dayandığı önceki CSV alanları korunmuştur. JPEG'in yeni doğrulama alanları ve DWT ön işlem ölçümü ek sonuçlardır.
