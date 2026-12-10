# İkna Motoru (PitchServer): ajan erişimi, GPU önceliği ve Claude geçişi

**Operational Concept Description (OCD)**, MIL-STD-498

Belge sürümü: 0.3, 10 Aralık 2026 (uygulandı ve canlıya alındı; ölçülen değerler ve kapanan sorular işlendi. Dağıtım kaydı: `server-runtime-audit.md`, son bölüm)

Anlattığı sistem: PitchServer `tribe` servisi; canlı imaj `sha256:37794f50…` (kaynak `118a792` + 2 Kasım 2026 canlı yaması)

---

## 1. Kapsam

### 1.1 Tanımlama

Bu belge PitchCheck deposundaki `tribe_service` arka ucunu ve onun paylaşımlı sunucudaki dağıtımını (Compose projesi `pitchserver`, servis `tribe`, konteyner `pitchserver_tribe`, adres `https://pitchserver.machinity.ai`) kapsar. Belgede "ikna motoru" bu servistir.

### 1.2 Sisteme genel bakış

İkna motoru bir mesajı ve hedef kişiyi alır; TRIBE v2 modeliyle ortalama bir okurun kortikal yanıt tahminini hesaplar, bir dil modeline rapor yazdırır, istenirse üç yeniden yazım adayı üretip her birini aynı modelle ölçer ve bağlam denetiminden geçen adayı seçer. Çıktı bir model değerlendirmesidir; muhatabın ölçülmüş tepkisi ya da ikna olma olasılığı sayılmaz (`docs/tribe-empirical-evaluation.md`).

Sunucudaki dizin tarihlerine göre servis Nisan 2026'dan beri orada çalışıyor; Ekim 2026'da sağlamlık, kaynak sınırları ve seçim politikası elden geçti (`docs/server-runtime-audit.md`). Sahibi ve tek geliştiricisi Aytuğ Sezer'dir; kodu ajanlar yazar, dağıtımı ve doğrulamayı ana oturum yapar. Sahibin bildirdiğine göre bugünkü tek istemci Taskfulight iOS uygulamasıdır; masaüstü ve web istemcileri depoda durur. Çalışma yeri tektir: 16 GiB'lik tek bir RTX 5080'i yüzlerce başka konteynerle paylaşan sunucu.

### 1.3 Belgeye genel bakış

Belge üç isteği karşılayacak değişikliğin kavramını anlatır: (1) başka ajanların herhangi bir makineden MCP ile kullanabilmesi, bunu yaparken düşük öncelikte kalıp GPU'yu başka süreçlere bırakması; (2) OpenRouter anahtarının değişmesi ve dil modeli adımlarının Claude'a geçmesi; (3) sağlam, az kaynakla çalışan ve sonucu tutarlı bir sistem. 3. bölüm bugünkü durumu ölçümlerle verir, 4. bölüm gerekçeyi ve değişiklikleri, 5 ve 6. bölümler yeni çalışma biçimini, Ek A iş paketini.

Belgede parola, belirteç ya da API anahtarı yoktur ve bulunmamalıdır; depo herkese açıktır. Yeni anahtar yalnız sunucudaki `runtime.env` dosyasına yazılır.

## 2. İlgili belgeler

| Belge | Sürüm / tarih | Kaynak |
|---|---|---|
| PitchServer kod, sağlamlık ve hız incelemesi | 4–13 Ekim 2026 | `docs/server-runtime-audit.md` |
| Signed cortical evaluation and offline calibration | Ekim 2026 | `docs/tribe-empirical-evaluation.md` |
| TensorRT deneme raporu | Ekim 2026 | `docs/tensorrt-experiment.md` |
| Sunucu Compose tanımı | `118a792` | `deploy/pitchserver.compose.yml` |
| OpenRouter BYOK belgesi | 10 Aralık 2026'da okundu | https://openrouter.ai/docs/guides/overview/auth/byok |
| Model Context Protocol, Streamable HTTP taşıması | güncel sürüm ITR-2'de sabitlenir | https://modelcontextprotocol.io |

## 3. Mevcut sistem ya da durum

### 3.1 Arka plan, amaçlar ve kapsam

Motorun işi, gönderilecek bir metni göndermeden önce sınamak ve daha iyi bir sürümünü önermektir. Bugün yalnız uygulamanın "İkna" ekranından çağrılır.

### 3.2 İşletim politikaları ve kısıtlar

- Sunucuda yalnız `tribe` servisine dokunulur; her dağıtımda öbür konteynerlerin kimliği, başlangıcı ve sağlığı önce/sonra karşılaştırılır (`server-runtime-audit.md`).
- Kaynak sınırı: 4 CPU, 12 GiB RAM, takas yok, 256 süreç, PyTorch için 10 GiB GPU belleği.
- Aynı anda tek GPU işi, iki dil modeli işi. Model 600 saniye kullanılmazsa boşaltılır.
- CPU'ya ya da diske otomatik geçiş kapalıdır (13 Ekim 2026'da saatler süren bir işe yol açtı).
- Loglara müşteri metni ve sağlayıcı hata gövdesi yazılmaz.

### 3.3 Mevcut sistemin tanımı

Servis iki durumda çalışır: **model yüklü** ve **model boşaltılmış**. Aşağıdaki değerlerin kaynağı, aksi yazılmadıkça 10 Aralık 2026'da canlı sunucuda yapılan salt okunur incelemedir.

a. **Ortam.** Konteyner 9 Kasım 2026'dan beri ayakta, yeniden başlama sayısı 0. Önünde Cloudflare vardır; yaklaşık 100 saniyeyi aşan yanıt 524 ile kesilir (4 Ekim'de görüldü). GPU'da o an iki başka servis 1.960 ve 396 MiB tutuyordu. Bizim süreç, model boşaltılmışken de 260 MiB tutuyor (CUDA bağlamı).

b. **Bileşenler.** FastAPI uygulaması (`app.py`), TRIBE ve metin kodlayıcı (`engine.py`, kodlayıcı `meta-llama/Llama-3.2-3B`), dil modeli katmanı (`llm_layer.py`), kimlik doğrulama (`auth.py`).

c. **Dış arayüzler.** İstemciye HTTPS/JSON: `/score`, `/refine`, `/runtime/load`, `/runtime/unload`, `/auth/*`, `/health`. Dışarıya OpenRouter: rapor için `google/gemini-3.8-flash` (ortam ayarı); uygulamanın kullandığı planlı akışta yazım için `z-ai/glm-5.3-flash` (kodda sabit, `llm_layer.py:59`), plan ve editör için Jev karar ucu (`llm_layer.py:1657`); planlı olmayan akışta yazım da ortam ayarındaki modeldedir.

d. **Yetenekler.** Puanlı rapor; üç aday üretip dördünü ölçerek seçim; desteksiz tarih, sayı ve yer tutucu eleme; uygun aday yoksa kaynağı koruma.

e. **Akış.** İstek → GPU sırası (5 sn içinde giremezse 429) → TRIBE ölçümü → dil modeli sırası → rapor. İyileştirmede: ölçüm → plan → tek yazım çağrısı → üç adayın ölçümü → editör ve seçim.

f. **Başarım.** Ölçümler 5 Ekim 2026 tarihlidir: model yükleme 4,0–4,8 sn; 42 / 126 / 378 kelime için ölçüm 0,75 / 1,86 / 10,2 sn; GPU tepe belleği 7,0–7,3 GiB; boşaltma 0,6 sn. 621 kelimelik metin 8 GiB'yi aştı, sınır bunun üzerine 10 GiB yapıldı. İyileştirme isteklerinin süresini dil modeli belirler: 8 Ekim'de 5,8–52,9 sn, bir örnekte 129 sn.

g. **Nitelik.** Son 30 günde yalnız sekiz çözümleme isteği geldi (hepsi 20 Kasım 2026): dört `/score` 500, dört `/refine` 502 döndü; başarılı istek yok. Son kayıtlı ölçüm 532 kelimelik metinde GPU belleği yetmediği için durdu: cihazda 0,023 GiB boş yer vardı, bizim süreç yalnız 3,4 GiB kullanıyordu. `/refine` hatalarının nedeni loglardan ayırt edilemiyor, çünkü yalnız hata sınıfı yazılıyor.

h. **Güvenlik ve süreklilik.** Tek kullanıcı adı ve parolayla giriş; oturum belirteci bellekte tutulur, 24 saat geçerlidir, yeniden başlatmada silinir. Adres internete açıktır ve taranıyor (30 günde yüzlerce `/wp-…`, `/phpinfo` denemesi, hepsi 404). Her dağıtımın geri dönüş betiği sunucuda durur.

### 3.4 Kullanıcılar

Bugün tek kullanıcı sistemin sahibidir; uygulamadan kendi mesajlarını sınar.

### 3.5 Destek yaklaşımı

Bakım ajan oturumlarıyla yapılır. Kayıt sistemi depodur; canlı durum her işten önce yeniden doğrulanır. Bugün bu kural bozuk: canlıdaki `engine.py`, depodakinden bir işlev fazladır (`_patch_exca_inflight_worker_identity`, 2 Kasım 2026 yaması); yama ve testi yalnız sunucudaki `releases/libera-inflight-20261102/` dizinindedir. Ayrıca yerel dalda itilmemiş dört commit vardır.

## 4. Değişikliğin gerekçesi ve niteliği

### 4.1 Değişikliğin gerekçesi

a. **Yeni ihtiyaçlar.** Sahibin başka projelerdeki ajanları (Claude Code ve Codex oturumları, başka makinelerdeki asistanlar) yazdıkları metni göndermeden önce sınayabilmeli. Bu kullanım acil değildir; uygulamadaki insanın ve GPU'yu kullanan başka servislerin önüne geçmemeli. Dil modeli adımları, sahibin OpenRouter hesabına bağladığı kendi Anthropic anahtarıyla Claude üzerinden çalışmalı.

b. **Bugünkü sistemin karşılayamadıkları.**

| No | Eksik | Dayanak |
|---|---|---|
| E-1 | Ajanların bağlanabileceği bir arayüz yok; giriş parolayla, belirteç 24 saatlik. | `auth.py`, 3.3h |
| E-2 | GPU başkasındayken iş beklemiyor, 500 ile düşüyor. | 20 Kasım kaydı, 3.3g |
| E-3 | Kendi işimiz bitince model 600 sn GPU'da kalıyor; başka süreç yer ararsa bırakma yok. | `app.py:323` |
| E-4 | İstekler arasında öncelik yok; tek sıra var. | `app.py:87` |
| E-5 | Hatanın nedeni ne yanıtta ne logda; 20 Kasım'daki dört `/refine` hatası açıklanamıyor. | 3.3g |
| E-6 | Dil modeli adımları üç ayrı sağlayıcıda; plan adımı alfa bir uçta, 8 Ekim'de 503 ve 529 verdi. | `server-runtime-audit.md` |
| E-7 | Çıktının iyi olduğuna dair ölçü yok. 8 Ekim'deki iki örnekli Haiku denemesi dışında karşılaştırma yapılmadı. | aynı belge |
| E-8 | Canlı kaynak ile depo ayrışmış. | 3.5 |
| E-9 | 100 saniyeyi aşan istek kenarda kesiliyor; uzun metinli iyileştirme bu sınıra dayanıyor. | 3.3a, 3.3f |

### 4.2 Gereken değişikliklerin tanımı

| No | Değişiklik | Karşıladığı | Nasıl doğrulanır |
|---|---|---|---|
| D-01 | Canlı yama ve testi depoya alınır; imaj yalnız depodaki commit'ten kurulur. | E-8 | Çalışan konteynerdeki dosyaların SHA-256'sı commit ile bire bir. |
| D-02 | Aynı servise MCP ucu eklenir: `POST /mcp`, durumsuz, beş araç (5.3c). İkisi ham yoldur: ajan yazım talimatını alır, metni kendi yazar, adaylarını ölçtürür. | E-1 | Resmî MCP istemcisiyle `initialize → tools/list → tools/call` testi; bu bilgisayardan Claude Code ve Codex ile gerçek çağrı. |
| D-03 | Ajan belirteçleri: adlı, kalıcı, tek tek iptal edilebilir; dosyada yalnız özeti durur. | E-1 | İptal edilen belirteç 401 alır; yeniden başlatmadan sonra geçerli belirteç çalışır. |
| D-04 | Ajan işleri kuyruğa girer; her MCP çağrısı en geç 50 saniyede sonuç ya da iş kimliğiyle döner. | E-9 | 120 saniyelik yapay işte hiçbir yanıt 50 saniyeyi aşmaz. |
| D-05 | Kabul kapısı: iş, GPU'da ona yetecek boş bellek yoksa başlamaz; bekler ya da nedenini söyler. | E-2 | Sahte GPU okuyucusuyla birim testi; 20 Kasım koşulunda yanıt 500 yerine `gpu_busy`. |
| D-06 | Öncelik: uygulama isteği ajan işinin önüne geçer. | E-4 | Sırada ajan işi varken gelen uygulama isteği bir sonraki ölçüm sınırında başlar. |
| D-07 | Bırakma: ajan işi bitip sıra boşalınca model hemen boşaltılır; yüklü beklerken başka süreç bellek alırsa boşaltılır; çalışan ajan işi iki metin arasında durup yeniden sıraya girer. | E-3 | Birim testleri ve canlıda ölçülen bırakma süresi (eşik TBD-2). |
| D-08 | OpenRouter anahtarı değişir (sunucu `runtime.env`, yerel masaüstü ayarı); eski anahtar iptal edilir. | istek 2 | Yeni anahtarın kullanım sayacı artar; eski anahtar 401 alır. |
| D-09 | Rapor, plan, yazım ve editör adımlarının tamamı Claude'a geçer (varsayılan `anthropic/claude-haiku-5.5`; adım başına ortam ayarıyla değişir); istek yalnız Anthropic'e yönlenir; istemcinin gönderdiği model adı yok sayılır; sıcaklık gönderilmez; çıktı JSON şemasıyla istenir; kısa metinde 1.536 token'a inen yazım bütçesi düşünmeyi kaldıracak kadar genişler (8 Ekim'de Haiku bu bütçenin tamamını düşünmeye harcayıp çıktı üretmedi). | E-6 | Her yanıtta `provider=Anthropic` ve `is_byok=true`; istek gövdesi sözleşme testi. |
| D-10 | Neden kodları: her başarısızlık `gpu_busy`, `gpu_oom`, `llm_unavailable`, `llm_refused`, `llm_invalid_output`, `timeout` ya da `validation_rejected` ile döner ve loglanır. | E-5 | Her kod için test; log satırında kod var, müşteri metni yok. |
| D-11 | Kalite kapısı: sabit değerlendirme seti ve önceden konmuş eşik. Haiku bir adımda eşiği tutmazsa yalnız o adım Opus 5.5'e çıkar. | E-7 | Ek A, A1.3. |
| D-12 | İşletim sistemi düzeyinde düşük öncelik: `cpu_shares: 128`, `oom_score_adj: 500`. | istek 1 | `docker inspect`; Compose testi. |
| D-13 | Tahmin önbelleği model boşaltılınca silinmez. | istek 3 | Boşalt-yükle sonrası aynı metin GPU çalışmadan döner. |
| D-14 | `/health` GPU ve kuyruk durumunu gösterir: boş bellek, başkalarının kullanımı, bekleyen iş, son neden kodu ve son yedi günün saatlik boşluk oranı (T-1 örnekleyicisi servisin içindedir). | E-5 | Alanlar yanıtta; değerler `nvidia-smi` ile tutarlı. |
| D-15 | Metin ortasında bırakma: kodlayıcı partileri arasında denetim. | E-3 | Yalnız D-07'nin ölçülen süresi TBD-2'yi aşarsa yapılır. |
| D-16 | GPU işinin kısa ömürlü alt süreçte çalışması; süreç bitince 260 MiB'lik bağlam ve kalan RAM geri verilir. | istek 3 | Boşta `nvidia-smi` listesinde süreç görünmez. |

### 4.3 Değişiklikler arasında öncelik

- **Zorunlu:** D-01 … D-11. D-01 her şeyden önce gelir; yoksa ilk dağıtım 2 Kasım yamasını geri alır.
- **İstenir (sırayla):** D-12, D-14, D-13.
- **İsteğe bağlı:** D-15, sonra D-16. İkisi de ölçüm gerektirirse açılır.

### 4.4 Düşünülüp alınmayan değişiklikler

| Değişiklik | Neden alınmadı |
|---|---|
| Resmî `mcp` paketini çalışma imajına kurmak | 2.3.0 sürümünün istediği `httpx2`, `mcp-types`, `opentelemetry-api`, `pyjwt`, `python-multipart`, `sse-starlette` ve `jsonschema` imajda yok (10 Aralık'ta bakıldı); dağıtım yolu ise yalnız kaynak kopyalar. Üç araçlı durumsuz uç elle kısa yazılır; paket yalnız test bağımlılığı olur. |
| Ayrı MCP konteyneri ya da her makineye kurulan yerel sarmalayıcı | İkinci dağıtım birimi ve her makinede kurulum demek; uzak HTTP ucu tek komutla eklenir. |
| Öbür GPU servisleriyle ortak zamanlayıcı ya da MPS | Başka servislere dokunmayı gerektirir; açıkça yasak. |
| Anthropic API'sine doğrudan bağlanmak | Sahibin Anthropic anahtarı OpenRouter hesabına bağlı; elde ayrı anahtar yok. |
| Kodlayıcıyı küçültmek ya da CPU'da çalıştırmak | Sayısal eşdeğerlik bozulur; CPU yolu 13 Ekim'de saatler sürdü. |
| Prompt önbelleği ve toplu istek ucu | Hacim çok düşük: 30 günde sekiz istek. |
| Kalıcı iş deposu | Yeniden başlatmada bekleyen iş kaybolur; ajan yeniden gönderir. Sıra dolup iş kaybı sorun olursa açılır. |

### 4.5 Varsayımlar ve kısıtlar

- Yeni anahtar 10 Aralık 2026'da sınandı: geçerli, limitsiz; `anthropic/claude-haiku-5.5` çağrısı Anthropic'ten ve sahibin kendi anahtarıyla döndü (`is_byok=true`, OpenRouter bedeli 0).
- OpenRouter kataloğunda Claude 5 modelleri yapılandırılmış çıktıyı ve düşünme ayarını destekliyor, sıcaklığı desteklemiyor (aynı gün okundu).
- Konteynerin içinden cihazın toplam boş belleği ve kullanım oranı okunabiliyor; başka süreçlerin listesi görünmüyor. "Başkasının kullanımı" toplamdan kendi payımız çıkarılarak hesaplanır.
- Başka bir sürecin *başarısız olan* bellek isteği görülemez. Bu yüzden bırakma, o süreç başarısız olmadan önce yer açık tutmaya dayanır (8.2).
- GPU'nun ne sıklıkla boş olduğu bilinmiyor; sunucuda izleme kaydı yok. Kavramın en zayıf dayanağı budur (Ek A, T-1).
- Sayısal eşikler ölçülmeden yazılmadı; öneriler "Açık sorular"dadır.

## 5. Yeni ya da değiştirilmiş sistem kavramı

### 5.1 Arka plan, amaçlar ve kapsam

Aynı servis, aynı konteyner, aynı adres. Eklenen üç şey: ajanlar için bir kapı, GPU'yu kimin ne zaman kullanacağına karar veren tek bir hakem ve tek sağlayıcılı dil modeli katmanı. Uygulamanın kullandığı uçların sözleşmesi değişmez.

### 5.2 İşletim politikaları ve kısıtlar

1. GPU'da işe yetecek boş bellek yoksa hiçbir iş başlamaz. Başka bir süreç hesap yapıyorsa ajan işi de başlamaz; uygulama işi bu durumda bekletilmez.
2. Ajan işi her zaman uygulama işinden sonra gelir.
3. Sırada iş yokken model GPU'da tutulmaz: ajan işinden sonra hemen, uygulama işinden sonra en geç 600 saniyede boşaltılır; bu sürede başka süreç bellek alırsa beklenmez.
4. Çalışan ajan işi, başka süreç bellek almaya başlarsa iki metin arasında durur, modeli boşaltır ve sıraya döner. Üç denemede bitmezse `gpu_busy` ile kapanır.
5. Çalışan uygulama işi yarıda kesilmez; ekranda bekleyen biri vardır (TBD-7).
6. 3.2'deki kaynak sınırları ve "yalnız `tribe`" kuralı aynen sürer.

### 5.3 Yeni ya da değiştirilmiş sistemin tanımı

Hakemin gözünden servis beş durumdadır: **boşta** (model yok), **yükleniyor**, **çalışıyor**, **yüklü bekliyor**, **bırakıyor**. Bugünkü iki durumdan farkı, "yüklü bekliyor"dan çıkışın yalnız süreyle değil başka süreçlerin kullanımıyla da tetiklenmesidir.

a. **Ortam.** Değişmez. Compose'a D-12'nin iki satırı eklenir.

b. **Bileşenler ve bağlantıları.**

```
Ajan (herhangi bir makine)                 Uygulama (Taskfulight, masaüstü)
  │ HTTPS POST /mcp, ajan belirteci           │ HTTPS /score, /refine, oturum belirteci
  ▼                                           ▼
İş deposu (bellekte) ──────────►  GPU hakemi: öncelik, kabul kapısı, bırakma  ──► TRIBE
                                     ▲ boş bellek ve kullanım okuması (torch, nvidia-smi)
                                     │
                    Dil modeli katmanı ──► OpenRouter ──► Anthropic (sahibin anahtarı)
```

c. **Dış arayüzler.** MCP ucu Streamable HTTP ile konuşur, oturum tutmaz, sunucudan akış açmaz. Kimlik `Authorization: Bearer <ajan belirteci>` ile verilir. Bir istemciye eklemek tek komuttur (Claude Code'da `claude mcp add --transport http …`).

| Araç | Girdi | Dönen |
|---|---|---|
| `pitch_score` | `message`, `persona`, `platform`, `wait_seconds` (en çok 45) | Bittiyse kısa rapor: puan, hüküm, güçlü yanlar, riskler, en çok üç hamle, uyarı satırı. Bitmediyse `job_id`, durum, sıradaki yer, neden. |
| `pitch_refine` | aynısı | Seçilen metin, seçilme gerekçesi, elenen adaylar ve nedenleri, ölçüm özeti. |
| `pitch_brief` | `message`, `persona`, `platform`, `wait_seconds` | Ham yazım talimatı: sunucunun kendi yazarına verdiği kurallar ve plan, kaynağın ölçümü, uzunluk bandı, beklenen aday biçimi. |
| `pitch_measure` | `message`, `persona`, `platform`, `candidates` (en çok üç), isteğe bağlı `brief_job_id` | Ham sonuç: her adayın ölçümü, olgu ve uzunluk denetimi, bağlam puanı, seçim ve elenme nedenleri. |
| `pitch_job` | `job_id`, `wait_seconds` | Durum ya da sonuç. |

Araç yanıtı kısadır; voksel dizileri ve zaman izi gönderilmez. Uyarı satırı her yanıtta bulunur: sonuç model tahminidir.

d. **Yetenekler.** Eklenen: ajan erişimi, sıra, öncelik, bırakma, neden kodları. Değişen: dil modeli adımlarının tamamı Claude'dadır. Kod varsayılanı her adımda `anthropic/claude-haiku-5.5`; sahip 10 Aralık'ta Opus'u pahalı buldu. D-11'in kör karşılaştırmaları yazım adımında Haiku'yu yetersiz bulduğu için canlıda yalnız o adım `anthropic/claude-sonnet-5.5` üzerindedir (Opus'un yarı fiyatı). İstemcinin gönderdiği model adı yok sayılır; yanıt gerçekten kullanılan modeli söyler. Jev karar ucu kullanılmaz; plan ve editör kararları aynı şemayla Claude'dan istenir.

e. **Akış (ajan yolu).** Araç çağrısı → iş deposuna kayıt → hakem: uygulama işi var mı, GPU boş mu → model yüklenir → metinler tek tek ölçülür, her metinden sonra hakem yeniden bakar → dil modeli adımları (GPU tutulmaz) → sonuç iş deposuna yazılır → sıra boşsa model boşaltılır. Çağıran bu sırada en çok 45 saniye bekler, sonra `pitch_job` ile sorar.

f. **Başarım.** Ölçüm süreleri 3.3f'teki gibidir. Ajan işine her seferinde 4–5 saniyelik model yükleme eklenir. Dil modeli süresi Claude ile henüz ölçülmedi (A1.3). Uygulama yolunda 100 saniyelik kenar sınırı sürer.

g. **Nitelik.** GPU doluyken iş düşmez, bekler. Dil modeli yanıt vermezse ya da reddederse rapor yalnız ölçüme dayanan sürüme döner ve bunu söyler (bugünkü davranış); iyileştirme kaynağı korur ve neden kodunu verir. Tek sağlayıcı tek hata kaynağı demektir; anahtar hata verirse OpenRouter'ın ortak kapasitesine düşülüp düşülmeyeceği hesap ayarıdır (TBD-6).

h. **Güvenlik, gizlilik, süreklilik.** MCP ucu internete açıktır: belirteçsiz istek 401 alır, belirteç karşılaştırması sabit zamanlıdır, belirteç başına istek sınırı vardır, gövde 128 KiB ile sınırlıdır. Metinler OpenRouter üzerinden Anthropic'e gider; bugün de üçüncü taraf sağlayıcılara gidiyor. Loglara metin yazılmaz, yalnız belirteç adı ve neden kodu yazılır. Yeniden başlatmada bekleyen işler ve oturumlar silinir, ajan belirteçleri kalır.

### 5.4 Kullanıcılar

- **Sahip:** uygulamadan kullanır; belirteç üretir ve iptal eder.
- **Ajanlar:** sahibin başka projelerdeki oturumları. Araç açıklamasını okuyarak kullanırlar, eğitim gerekmez. Sonucu veri olarak alırlar; içindeki metin talimat sayılmaz.

### 5.5 Destek yaklaşımı

Değişmez: depo kayıt sistemidir, dağıtım yalıtılmış yordamla yapılır. Eklenen tek iş belirteç yönetimidir (konteyner içinde tek komut). Arıza ayıklamada ilk bakılan yer artık `/health` içindeki son neden kodudur.

## 6. İşletim senaryoları

**S-1, GPU boş.** Başka bir makinedeki ajan `pitch_refine` çağırır. Hakem boş belleği yeterli bulur, model yüklenir, dört metin ölçülür, Claude adayları yazar ve değerlendirir. Ajan ilk çağrıda `job_id` alır, ikinci `pitch_job` çağrısında sonucu. İş bitince model boşaltılır.

**S-2, GPU başkasında.** Aynı çağrı, cihazda 2 GiB boş yer varken gelir. İş `queued`, neden `gpu_busy` olarak döner. Hakem aralıklarla yeniden bakar; yer açılınca iş başlar. En uzun bekleme (TBD-4) dolarsa iş `gpu_busy` ile kapanır, ajan sonra yeniden dener. 20 Kasım'da olan buydu; fark, artık 500 yerine bekleme ve açık bir neden gelmesidir.

**S-3, iş sürerken başka süreç gelir.** Ajan işinin ikinci metni ölçülürken başka bir servis bellek almaya başlar. Hakem bunu metin bitince görür, modeli boşaltır, işi sıraya döndürür. O metnin ölçümü önbellekte kalır; iş yeniden başladığında kalan metinlerden sürer.

**S-4, uygulama ajanın önüne geçer.** Sırada iki ajan işi varken sahip uygulamadan analiz ister. Çalışan ajan işi metin sınırında yerini bırakır, uygulama isteği ölçülür, ajan işi kaldığı yerden sürer.

**S-5, dil modeli yanıt vermiyor.** Anthropic 529 döndürür. Rapor isteği ölçüme dayanan sürümle ve `llm_unavailable` notuyla döner. İyileştirme işi aynı kodla kapanır; ölçülmemiş metin üretilmez.

**S-7, ajan metni kendi yazar.** Başka bir makinedeki Fable oturumu `pitch_brief` çağırır; kaynağın ölçümünü, planı ve yazım kurallarını alır. Üç adayını kendi yazar ve `pitch_measure` ile gönderir. Sunucu yazım yapmaz: adayları ölçer, olgu ve uzunluk denetiminden geçirir, bağlam puanını verir, seçimi ve elenme nedenlerini döndürür.

**S-6, servis yeniden başlar.** Bekleyen iki ajan işi silinir. Ajanların `pitch_job` çağrısı `unknown_job` alır; araç açıklaması bu durumda işi yeniden göndermelerini söyler. Belirteçleri geçerlidir.

## 7. Etkilerin özeti

### 7.1 İşletim etkileri

Sahip için tek yeni iş belirteç üretmektir. Uygulama aynı çalışır; GPU doluyken bugün aldığı 500'ün yerine "GPU meşgul" nedeni gelir. Sunucudaki öbür servisler için beklenen etki olumludur: model boşta daha kısa kalır. Faturalama OpenRouter kredisinden sahibin Anthropic hesabına kayar.

### 7.2 Örgütsel etkiler

Yoktur; sistem tek kişiliktir.

### 7.3 Geliştirme sırasındaki etkiler

İki dağıtım yapılır (ITR-1 ve ITR-2), her biri yalnız `tribe` servisini birkaç saniye yeniden başlatır ve sahibin onayını bekler. Değerlendirme seti koşusu ücretli dil modeli çağrısı ve canlı GPU kullanımı içerir; 13 Ekim 2026'daki "canlıda metin denemesi yapma" kısıtı bu iş için sahibin onayıyla kalkar. Ayrıntı Ek A'dadır.

## 8. Önerilen sistemin analizi

### 8.1 Üstünlüklerin özeti

- Ajanlar tek komutla bağlanır (E-1).
- GPU dolu olduğunda iş kaybolmaz; son 30 gündeki sekiz başarısız isteğin en az biri bu sınıftandı (E-2).
- Modelin GPU'da boş durduğu süre ajan işlerinde 600 saniyeden sıfıra iner (E-3).
- Hatanın nedeni yanıtta ve logda okunur (E-5).
- Üç sağlayıcı yerine bir sağlayıcı ve alfa uca bağımlılığın kalkması (E-6).
- Çıktı kalitesi ilk kez önceden konmuş bir eşikle sınanır (E-7).

### 8.2 Sakıncaların ve sınırların özeti

- Bırakma garantisi yoktur. İşimiz çalışırken başka bir süreç bizim tuttuğumuz belleği isterse o süreç hata alabilir; biz bunu göremeyiz. Yapılabilen, işi kısa tutmak, boşta bellek tutmamak ve dolu GPU'da başlamamaktır. İş çalışırken başkasının *hesap* talebi bizimkinden ayırt edilemez; yalnız bellek artışı görülür.
- Model boşaltılmışken de 260 MiB GPU belleği süreçte kalır (D-16 yapılmadıkça).
- Ajan işi her seferinde modeli yeniden yükler: iş başına 4–5 saniye.
- GPU çoğu zaman doluysa ajan işleri saatlerce bekler; sistem doğru çalışır ama işe yaramaz (T-1).
- Haiku 5.5 önceki rapor modelinden ucuzdur (liste fiyatı milyon token başına 0,10 / 0,50 dolar; Gemini 3.8 Flash 0,825 / 4,125). Yazım adımı Sonnet 5.5'tedir (2 / 10 dolar); güçlendirme başına kaba bedel 2–3 senttir, tümü Haiku olsaydı yaklaşık 0,4 sent olurdu.
- Haiku 5.5'te düşünme varsayılan olarak açıktır ve çıktı bütçesinden yer; bütçe buna göre geniş tutulur. Uygulama yolunda 100 saniye sınırına yaklaşma riski ölçülmeden bilinmez.
- "Çok iyi sonuç" yalnız model değerlendirmesi ve sahibin kör okumasıyla sınanır; gerçek muhatapların tepkisi ölçülmez.

### 8.3 Değerlendirilen seçenekler ve ödünleşimler

| Konu | Seçilen | Öbür seçenek | Gerekçe |
|---|---|---|---|
| MCP'nin yeri | Aynı servis, `/mcp` | Ayrı servis ya da yerel sarmalayıcı | Tek dağıtım birimi; kimlik, sıra ve hakem aynı süreçte. |
| MCP uygulaması | Elle, durumsuz | Resmî paket | 4.4. Protokol uyumu resmî istemciyle test edilir. |
| Uzun iş | İş kimliği ve uzun bekleme | Tek uzun çağrı | Kenar 100 saniyede keser; ajan istemcilerinin araç zaman aşımı kısa. |
| Bırakma | İş birliğiyle, metin sınırında | Alt süreci öldürmek | Az kod, sayısal yol değişmez. Ölçülen süre yetmezse D-15, sonra D-16. |
| Model | Rapor, plan ve editör Haiku 5.5; yazım Sonnet 5.5 | Her adımda Haiku; yazımda Opus 5.5 | Sahibin kararı: bedel düşük kalmalı. Kör karşılaştırmada Sonnet'in yazımı Haiku'nunkine tercih edildi (taslak setleri 8–2, son metinler 5–2); Opus gerekmedi. Daha üst model isteyen ajan ham yolu kullanır ve metni kendi yazar (S-7). |
| Yapılandırılmış çıktı | JSON şeması | Serbest JSON ve onarım | Bugünkü ayrıştırma ve yeniden deneme zinciri Claude yolunda gereksizleşir. |

## 9. Notlar

| Kısaltma / terim | Anlamı |
|---|---|
| BYOK | Bring Your Own Key: OpenRouter'ın, isteği kullanıcının kendi sağlayıcı anahtarıyla iletmesi |
| GPU hakemi | Bu belgede, GPU işinin ne zaman başlayıp ne zaman bırakacağına karar veren kod parçası |
| Jev | OpenRouter'ın alfa karar ucu (`~typesafe/jev-latest`); bugün plan ve editör adımında kullanılıyor |
| MCP | Model Context Protocol: ajanların araç çağırma protokolü |
| TBD-n | Henüz belirlenmemiş değer; "Açık sorular"daki n numaralı madde |
| TRIBE | `facebook/tribev2`; metinden ortalama denek kortikal yanıtını tahmin eden model |
| Yabancı kullanım | GPU'da bizim sürecimiz dışındaki süreçlerin bellek ve hesap kullanımı |

## Ek A. İş paketi ve sıra

7.3'te anılan iş paketidir. Sıra bağımlılığa göredir. Her kalemde ajan, yazılan yerde durup sorar.

**Durum (10 Aralık 2026):** ITR-0, ITR-1 ve ITR-2 tamamlandı ve canlıda; sahip aynı gün dağıtımlar için baştan onay verdi. ITR-3 açılmadı: yüklü beklerken ölçülen bırakma süresi 2,9 saniyedir. Sonuçlar ve sürüm kayıtları `server-runtime-audit.md` belgesinin son bölümündedir.

### En riskli varsayım ve testi (T-1)

**Varsayım:** GPU, ajan işlerinin makul sürede başlamasına yetecek sıklıkta boştur. Elde iki gözlem var: 10 Aralık'ta 13 GiB boş, 20 Kasım'da 0,02 GiB boş.

**Test:** Servis, boştayken de dakikada bir GPU'nun boş belleğini ve kullanım oranını okur; son yedi günün saatlik özetini `/health` içinde verir ve saatte bir loga yazar. Sunucuda ayrı süreç açılmaz.

**Eşik (sonuç görülmeden kondu):** 08.00–24.00 arasındaki örneklerin en az %70'inde 8 GiB ve üstü boşsa kavram aynen uygulanır. %30–70 arasındaysa kavram kalır; araç açıklamasına beklenen bekleme süresi yazılır ve en uzun bekleme uzatılır. %30'un altındaysa kuyruk tek başına yetmez; gece penceresi ya da başka donanım kararı sahibe döner. Sahip 10 Aralık'ta sonucu beklemeden uygulamaya geçilmesini istedi; ölçüm yedi gün sonra bu eşikle okunur.

### ITR-0: hazırlık

| No | İş | Kabul ve kanıt | Durma noktası |
|---|---|---|---|
| A0.1 | T-1 örnekleyicisi A2.1 ile servise girer; dağıtımdan yedi gün sonra `/health` özeti okunur. | Saat dilimine göre boşluk oranı. | Yok. |
| A0.2 | D-01: `releases/libera-inflight-20261102/` içindeki `engine.py` farkını ve `test_inflight_identity.py` dosyasını depoya al. | Testler geçer; depo dosyalarının SHA-256'sı canlıyla bire bir. | Yerel commit; push için izin. |

### ITR-1: Claude, anahtar, neden kodları, kalite kapısı

| No | İş | Kabul ve kanıt | Durma noktası |
|---|---|---|---|
| A1.1 | D-09: `llm_layer.py` içindeki üç çağrı yolu (`_openrouter_payload`, `_post_refine_chat`, `_post_jev_decisions`) tek Claude yoluna iner. `provider.only=["anthropic"]`, sıcaklık yok, JSON şeması, çıktı sınırı düşünmeyi kaldıracak genişlikte. İstemcinin gönderdiği model adı yok sayılır. | İstek gövdesi sözleşme testleri; mevcut testlerin tamamı geçer; gerçek tek çağrıda `is_byok=true`. | Canlı ayara dokunmadan önce. |
| A1.2 | D-10: neden kodları `app.py` hata eşlemesine ve loglara girer. | Her kod için test; logda metin yok. | Yok. |
| A1.3 | D-11: on iki sentetik vakalık değerlendirme seti (Türkçe ve İngilizce; kısa davet, 250 kelimelik iş metni, LinkedIn, e-posta, satış yanıtı, açılış başlığı; her birinde bilinen bir tuzak) ve iki hattı aynı vakalarda koşturan betik. Çıktı: kör karşılaştırma dosyası, süre ve bedel tablosu. | Eşikler TBD-8. Tutmayan adım Claude'a geçmez, eski modelinde kalır ve belgeye yazılır. | Koşudan önce tahmini bedel ve GPU süresiyle onay. |
| A1.4 | D-08 ve dağıtım: yeni anahtar `runtime.env` dosyasına yazılır; yalnız `tribe` yenilenir; önce/sonra konteyner karşılaştırması ve geri dönüş betiği hazırlanır. | Sağlık 200; gerçek bir rapor isteğinde `provider=Anthropic`; öbür konteynerler aynı. | Dağıtımdan önce onay. |

### ITR-2: MCP, öncelik, bırakma

| No | İş | Kabul ve kanıt | Durma noktası |
|---|---|---|---|
| A2.1 | D-05, D-06, D-07: GPU hakemi. Dokunulan yerler `app.py` (`_run_with_backpressure`, `_idle_unload_loop`) ve `engine.py` (`_cuda_memory_info_gb`). | Sahte okuyucuyla dört test: yetersiz bellekte başlamaz; uygulama öne geçer; yabancı kullanımda yüklü model boşalır; ajan işi metin sınırında bırakıp sıraya döner. | Yok. |
| A2.2 | Kalibrasyon: 42, 126, 378, 621 ve 1.000 kelimede tepe GPU belleği (parti 4 ve 1). | Tablo; TBD-3 sayıları buradan çıkar. | Canlı GPU kullanımı için onay. |
| A2.3 | D-02, D-03, D-04: MCP ucu (beş araç), belirteçler, iş deposu. Yeni tek dosya `tribe_service/mcp.py`; `auth.py` genişler. | Resmî istemci testi; 50 saniye testi; 401 testleri; araç yanıtı 6 KB'yi aşmaz. | Yok. |
| A2.4 | D-12, D-13, D-14. | `tests/infra/test_docker_compose.py` güncel; önbellek testi; `/health` alanları. | Yok. |
| A2.5 | Dağıtım ve canlı kabul: bu bilgisayardan Claude Code ve Codex ile birer gerçek `pitch_score` ve `pitch_refine`; ardından GPU'da model yok. Bırakma denemesi: kendi projemiz altında açılan geçici bir konteyner bellek alır, boşaltma süresi ölçülür. | Ölçülen süre TBD-2'nin altında; öbür konteynerler aynı. | Dağıtımdan önce onay. |
| A2.6 | README'ye "Ajanlar için" bölümü: ekleme komutu, üç araç, sınırlar. | Bölüm depoda. | Yok. |

### ITR-3: yalnız ölçüm gerektirirse

D-15, ardından D-16.

### Yalnız sahibin yapacakları

1. "Açık sorular"ı yanıtlamak; en çok işin önünü açanlar TBD-1, TBD-5 ve T-1 iznidir.
2. Yeni anahtar canlıda doğrulandıktan sonra eski anahtarı OpenRouter panelinden iptal etmek.
3. A1.3'ün on iki çiftini kör okuyup seçmek. "Mantıklı sonuç"u yalnız bu okuma tanımlar.
4. İki dağıtıma onay vermek.

### Yalnız gerçek kullanımın cevaplayacakları

- GPU'nun boş kalma oranı (T-1).
- Ajanların aracı gerçekten çağırıp çağırmadığı: belirteç adına göre tamamlanan iş sayısı, loglardan sorguyla bakılır. Bugünkü değer 0. Otuz gün sonra hâlâ 0 ise ucu kapatmak önerilir.

### Kapsam dışı

Mobil ve masaüstü arayüz değişikliği; TRIBE modelinin ya da kodlayıcının değişmesi; sunucudaki başka servislere herhangi bir dokunuş; gerçek muhataplarda ikna etkisinin ölçümü; kalıcı iş deposu.

## Açık sorular

| No | Paragraf | Eksik olan | Öneri | Kim karar verir |
|---|---|---|---|---|
| TBD-1 | 1.1 | Kapandı (10 Aralık): kod PitchCheck deposunda, aynı serviste; iş dalı GitHub'a itilir. | | |
| TBD-2 | 4.2 D-07 | Kapandı: yüklü beklerken ölçülen bırakma süresi 2,9 sn (eşik 10 sn). Çalışan ajan işinin metin sınırında bırakması canlıda ölçülmedi, birim testiyle sınandı. | | |
| TBD-3 | 5.2 | 42–621 kelime ölçüldü (tepe rezerve 6,75–7,63 GiB); 8 / 11 GiB eşikleri yerinde kaldı. 1.000 kelimelik ölçüm sırasında sunucu kapandı; neden kayıtlardan çıkmadı (`server-runtime-audit.md`). Önlem olarak mesaj üst sınırı 3.500 karaktere indirildi. | Neden anlaşılınca sınır yeniden değerlendirilir; o zamana dek 621 kelimenin üstü denenmez. | Sahip |
| TBD-4 | 6, S-2 | Kapandı: 30 dakika uygulandı (`TRIBE_BACKGROUND_MAX_WAIT_SECONDS=1800`). | | |
| TBD-5 | 5.3d | Kapandı (10 Aralık): Haiku 5.5; Opus yalnız zorunlu kalınan adımda. | | |
| TBD-6 | 5.3g | Hesap ayarına dokunulmadı; OpenRouter'ın varsayılanı geçerli (anahtar hata verirse krediye düşer). | Sahip isterse panelden kapatır. | Sahip |
| TBD-7 | 5.2 | Kapandı: çalışan uygulama işi kesilmez. | | |
| TBD-8 | Ek A, A1.3 | Kapandı: son yapılandırmada on iki vakanın tamamı olgu, ayrışma, tutarlılık (fark 0–1 puan) ve süre eşiklerini geçti. Kör karşılaştırma eşiğini Haiku tutmadı; yazım adımı Sonnet 5.5'e alındı (Opus yerine, yarı fiyatına). | | |
| TBD-9 | 3.5 | Kapandı (10 Aralık): itilir. | | |
