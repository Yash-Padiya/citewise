# citewise

**Kaynağını gösteren ve atıflarını doğrulayan agentic RAG şablonu.**
İstediğin belgeleri yükle, ChatGPT benzeri arayüzden soru sor; her bilginin hangi pasajdan geldiğini gösteren
cevaplar al. Getirilen bir pasajla eşleşmeyen atıflar gerçekmiş gibi gösterilmez, işaretlenir.

[English](README.md) · **Türkçe**

![Doğrulanmış atıflar ve kaynak kartlarıyla sohbet](docs/chat.jpg)

## Özellikler

- **Agentic arama** — LangGraph agent'ı aramaya gerek olup olmadığına, hangi sorguyla ve kaç kez arayacağına kendisi
  karar verir.
- **Hibrit arama** — dense embedding'lere BM25 tarzı sözcüksel bir vektör eşlik eder, Qdrant ikisini birleştirir; form
  numarası, ürün adı gibi birebir terimler de bulunur. İstenirse bir reranker sonuçları yeniden sıralar.
- **Pasaj düzeyinde doğrulanan atıflar** — agent kullandığı pasajı tam olarak gösterir (`[leave-policy.md#3]`) ve her
  atıf, o sohbette aracın gerçekten getirdiği pasajlarla karşılaştırılır; eşleşenler numaralı linke dönüşür,
  getirilmemiş bir şeye yapılan atıflar `[?]` ve uyarıyla gösterilir.
- **Kaynak görüntüleyici** — her atıf belgenin tamamını açar ve atıf yapılan pasajı vurgular (parçalar orijinal metnin
  birebir karakter dilimleri olduğu için vurgu tam yerine oturur).
- **İlgi kapısı (gate)** — ucuz bir evet/hayır model çağrısı, konu dışı soruları arama, agent ve hafıza çalışmadan
  durdurur; istenirse Jev ya da açık kaynak Clef gibi özel bir karar modeliyle değiştirilebilir (aşağıya bak).
- **İki katmanlı hafıza** — sohbet geçmişi otomatik sıkıştırılır (eski turlar arka planda özetlenir); mem0 ile
  kullanıcı başına uzun vadeli hafıza sohbetler arasında taşınır.
- **Tamamen async, birbirini beklemeyen sohbetler** — birden çok sohbet paralel cevaplanır; kenar çubuğu bekleyen ve
  okunmamış sohbetleri gösterir; kaynak sayfasına gidip dönünce, cevap üretilirken bile kaldığın yerden devam edersin.
- **Modelden bağımsız** — uygulama yalnızca `chat` ve `embedding` takma adlarını (bir de isteğe bağlı `rerank`'i) bilir. Sağlayıcıyı `litellm.yaml`'da
  değiştirirsin (DeepSeek, OpenAI, Anthropic, Gemini, yerel Ollama…), kod değişmez.
- **Küçük ve okunur** — 1.000 satırdan az Python, frontend derleme adımı yok, API'de pydantic yerine `msgspec`.

## Kullanılan teknolojiler

| Katman | Seçim | Neden |
| --- | --- | --- |
| Agent orkestrasyonu | [LangGraph](https://github.com/langchain-ai/langgraph) | Açık state grafı, araç döngüsü, async SQLite checkpointer |
| Vektör veritabanı | [Qdrant](https://qdrant.tech) | RRF ile birleştirilen hibrit dense + sparse arama; tam metinleri de saklar (vektörsüz koleksiyon) |
| Model gateway | [LiteLLM](https://github.com/BerriAI/litellm) proxy | Tüm modeller için tek OpenAI uyumlu uç; sağlayıcı ayardan değişir |
| Sohbet modeli (varsayılan) | DeepSeek (`deepseek-flash`) | Düşük maliyetle güçlü tool calling; herhangi bir LiteLLM modeliyle değişir |
| Embedding (varsayılan) | [Ollama](https://ollama.com) üzerinden [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | Yerelde çalışan küçük, çok dilli model |
| İlgi kapısı (isteğe bağlı) | [Clef / Clef-flash](https://huggingface.co/Cloudflare/clef-flash) | Açık ağırlıklı (Apache-2.0) karar modelleri, Jev uyumlu API |
| Uzun vadeli hafıza | [mem0](https://github.com/mem0ai/mem0) | Her kullanıcı hakkındaki kalıcı bilgileri çıkarır ve birleştirir |
| API | [FastAPI](https://fastapi.tiangolo.com) + [msgspec](https://jcristharif.com/msgspec/) | Async uçlar, hızlı ve katı doğrulama |
| Sohbet geçmişi | SQLite | Sohbetler ve checkpoint'ler için bakım gerektirmeyen depolama |
| Arayüz | Düz HTML/CSS/JS + marked + DOMPurify | Derleme yok; temizlenmiş markdown; açık/koyu tema |
| Araçlar | [uv](https://docs.astral.sh/uv/), [ruff](https://docs.astral.sh/ruff/), Docker Compose | Tekrarlanabilir ortam, lint/format, tek komutla altyapı |

## Nasıl çalışır

```mermaid
flowchart LR
    UI[Tarayıcı arayüzü] -->|POST /ask| API[FastAPI]
    API --> G{gate<br/>konuyla ilgili mi?}
    G -->|hayır| R[sabit cevap]
    G -->|evet| M[recall<br/>mem0 bilgileri]
    M --> A[agent<br/>sohbet modeli]
    A -->|araç çağrısı| T[search_docs]
    T -->|pasajlar + artifact| A
    A -->|son cevap| W[remember<br/>mem0, arka planda]
    W --> C[cite<br/>atıf doğrulama]
    C --> UI
    T <--> Q[(Qdrant)]
    A <--> L[[LiteLLM gateway]]
    T <--> L
```

1. **Gate** — kapı modeli son birkaç mesajı görür ve `{"relevant": true|false}` döner. Konu dışı sorular sabit bir
   cevap alır ve yalnızca bir küçük çağrıya mal olur.
2. **Recall** — mem0 bu kullanıcı hakkında bildiklerini (ad, rol, tercihler) system prompt'a ekler.
3. **Agent ⇄ araçlar** — agent `search_docs`'u gerektiği kadar çağırır. Araç modele her pasajı bir
   `Source: [leave-policy.md#3]` satırıyla (kaynak adı + parça numarası) gönderir, ham sonuçları (kaynak, parça,
   konum, skor) ise araç mesajında LangChain *artifact*'ı olarak tutar.
4. **Remember** — soru ve cevap arka planda mem0'a gider, cevap gecikmez.
5. **Cite** — `app/citations.py` cevaptaki her atfı sohbette duran artifact'larla eşler: `[kaynak#n]` gerçekten
   getirilmiş bir parça olmalıdır; belge düzeyindeki `[kaynak]` o belgenin getirilen en yüksek skorlu parçasına düşer.
   Atıf yapılan her parça kendi numarasını (ve kaynak kartını) alır, böylece her işaret kendi pasajını vurgular.
   Eşleme büyük/küçük harfe, `Source:`/`Kaynak:` önekine, sondaki noktaya ve `[a.md#1; b.md#2]` listelerine
   toleranslıdır. Atıfa benzeyen (dosya uzantısı, yol, `#n` eki ya da önek içeren) ama hiçbir şeyle eşleşmeyen köşeli
   parantezler `[?]` olarak gösterilir ve doğrulanamayan olarak listelenir; diğer köşeli parantezli metinler, kod ve
   onay kutuları olduğu gibi kalır.
6. **Toparlama** — cevaptan sonra arka plandaki bir görev uzun geçmişi sıkıştırır (son 2 tur aynen kalır, gerisi
   özetlenir) ve eski checkpoint'leri siler. Aynı sohbete gelen yeni soru bunun bitmesini bekler.

**Arama.** Her parçanın iki vektörü var: anlamı taşıyan bir dense embedding ve birebir kelimeleri taşıyan sparse
(sözcüksel) bir vektör. Sparse taraf model istemez: kelimeler büyük/küçük harf ve aksanlardan arındırılır (`İzin`,
`izin` ve `IZIN` eşleşir, `sirket` de `şirket`'i bulur), indekslere hash'lenir ve BM25 tarzı ağırlıklandırılır; IDF'yi
koleksiyon genelinde Qdrant uygular. Arama ikisini de çalıştırıp iki sıralamayı Reciprocal Rank Fusion ile birleştirir;
bu yüzden sonuçlardaki `score` cosine benzerliği değil, sıraya dayalı bir birleşim skorudur (ya da reranker'ın
skoru). `RERANK_MODEL` ayarlıysa birleşik ilk `k × 4` sonuç gateway'in `/rerank` ucundan geçer; bu çağrı hata verirse
birleşik sıra kullanılır.

Bu, *atıf yapılan pasajın gerçekten getirildiğini* doğrular; her cümlenin o pasajdan çıktığını değil. Cümle
düzeyinde kontrol (NLI ya da LLM-hakem) doğal bir sonraki adım.

## Hızlı başlangıç

**Gerekenler:** Docker, [uv](https://docs.astral.sh/uv/getting-started/installation/),
[Ollama](https://ollama.com/download) ve bir [DeepSeek API anahtarı](https://platform.deepseek.com)
(ya da `chat` takma adını yerel bir modele çevir, aşağıya bak).

```bash
git clone https://github.com/mustafacavusoglu/citewise.git
cd citewise

ollama pull qwen3-embedding:0.6b
cp .env.example .env          # LITELLM_MASTER_KEY, INGEST_KEY, DEEPSEEK_API_KEY değerlerini doldur
docker compose up -d          # Qdrant + LiteLLM, yalnızca 127.0.0.1'de
uv sync
uv run --env-file .env uvicorn app.main:app --port 8000
```

İkinci bir terminalde örnek veriyi (kurgusal bir şirketin çalışan el kitabı) yükle ve http://localhost:8000 adresini aç:

```bash
uv run --env-file .env python -m scripts.ingest data/sample
```

Dene: *"How many vacation days do new employees get?"* ya da Türkçe *"Yeni çalışanlar kaç gün izin alıyor?"* —
agent kullanıcının dilinde cevap verir.

## Kendi belgelerinle kullan

1. `.md`, `.txt`, `.pdf`, `.docx` ya da `.json` dosyalarını bir klasöre koy ve
   `uv run --env-file .env python -m scripts.ingest <klasör>` çalıştır. Göreli dosya yolu agent'ın atıf yaptığı kaynak
   adı olur; ilk `# başlık` da başlık olur. PDF ve DOCX metnini script çıkarır ve düz metin olarak saklanır, vurgular da
   bu metne işaret eder; başlık belge özelliklerinden, yoksa ilk başlıktan (DOCX), o da yoksa dosya adından gelir. Metin
   katmanı olmayan (taranmış) PDF'ler bir mesajla atlanır: önce OCR'dan geçir.
   `.json` dosyası olduğu gibi gönderilir ve istediğin metadata'yı taşıyabilir:
   ```json
   {"source": "sozlesmeler/acme-2026.md", "text": "…", "metadata": {"title": "Acme Sözleşmesi", "imza": "2026-03-01"}}
   ```
   Aynı `source` tekrar yüklenirse yenisiyle değiştirilir; yeni sürümde artık olmayan parçalar da silinir (kimlikler
   kaynak adından türetilir). Bir belgeyi kaldırmak için yükleme anahtarıyla `DELETE /documents/{doc_id}` çağır
   (`doc_id` `/search` sonuçlarında var):
   ```bash
   curl -X DELETE -H "Authorization: Bearer $INGEST_KEY" http://localhost:8000/documents/<doc_id>
   ```
2. `.env` içinde `KB_TOPIC`'i belgeleri anlatan tek bir satıra çevir — kapı ve system prompt bunu kullanır.
3. `app/static/index.html` içindeki dört örnek soruyu düzenle.
4. Örnek veriyi silmek için Qdrant volume'ünü sil: `docker compose down -v`.

**Modeli değiştir** — `litellm.yaml`'ı düzenle, takma adları koru:

```yaml
- model_name: chat
  litellm_params:
    model: ollama_chat/qwen3:8b            # tamamen yerel; ya da openai/gpt-…, anthropic/claude-…, gemini/…
    api_base: http://host.docker.internal:11434
```

Embedding modelini değiştirirsen `EMBED_DIM`'i yeni vektör boyutuna, `EMBED_QUERY_PREFIX`'i de modele göre ayarla
(talimat öneki kullanmayan modellerde boş bırak) ve belgeleri yeniden yükle.

**Hibrit aramadan önceki bir sürümden geçiyorsan:** parça koleksiyonunda artık adlandırılmış dense ve sparse vektörler
var. API eski bir koleksiyonla (ya da `EMBED_DIM`'i farklı olanla) açılmaz ve nedenini söyler. `COLLECTION`'a yeni bir
ad verip belgeleri yeniden yükle ya da `docker compose down -v` ile sıfırdan başla; bu mem0 hafızasını da siler.

## Uzun vadeli hafıza (mem0)

Ayrıca kurulacak ya da kayıt olunacak bir şey yok: citewise, barındırılan mem0 platformunu değil açık kaynak `mem0ai`
paketini uygulamanın içinde çalıştırır; mem0 API anahtarı gerekmez.

- Aynı LiteLLM gateway'ini (bilgi çıkarmak için `chat`, indekslemek için `embedding`) ve aynı Qdrant sunucusunu
  kullanır; ilk açılışta `memories` koleksiyonunu kendisi oluşturur.
- Değişiklik kaydı (`history.db`) ve `config.json` proje içindeki `.mem0/` klasörüne yazılır (`MEM0_DIR` ile
  taşınabilir); telemetri kapalıdır.
- Sohbet modeli JSON çıktısını (`response_format: json_object`) desteklemelidir. LiteLLM üzerinden DeepSeek, OpenAI,
  Anthropic modelleri ve çoğu Ollama modeli destekler.
- Yalnızca kullanıcıya dair bilgileri (ad, rol, tercihler, hedefler) tutması, belge içeriğini tutmaması söylenir —
  `app/memory.py` içindeki `custom_instructions`'a bak.
- Kayıtlar her cevaptan sonra arka planda yapılır; yeni bir bilginin `GET /memories/{user}`'da görünmesi birkaç saniye
  sürebilir.

## Özel bir karar modeli kullanmak (Jev, Clef)

İlgi kapısı tek bir küçük fonksiyondur: `app/agent.py` içindeki `gate()`. Varsayılan olarak `GATE_MODEL` takma adına
JSON modunda `{"relevant": true|false}` sorar; yani `litellm.yaml`'daki her sohbet modeli çalışır. Maliyeti düşürmenin
kolay yolu `GATE_MODEL`'i daha ucuz ve hızlı bir takma ada yönlendirmektir.

[TypeSafe'in Jev'i](https://arize.com/blog/typesafe-jev-llm-judge/) gibi karar modelleri tam bu tür evet/hayır
adımları için yapılmıştır: metin üretmek yerine, senin tanımladığın her cevap için bir olasılık döndürürler. API'leri
genellikle OpenAI uyumlu değildir (LiteLLM Jev'e
[pass-through yolu](https://docs.litellm.ai/docs/pass_through/typesafe) ile ulaşır); bu yüzden takma adı değil
`gate()`'in gövdesini değiştir:

```python
async def gate(state: State) -> dict:
    recent = [m for m in state["messages"] if m.type in ("human", "ai") and m.content][-5:]
    transcript = "\n".join(f"{m.type}: {m.content[:300]}" for m in recent)
    try:
        scores = await decide(transcript, choices=["relevant", "off-topic"])  # karar modeli istemcin
        relevant = scores["relevant"] >= 0.5  # eşiği gerçek sorularla ayarla
    except Exception:
        log.exception("gate failed; treating the question as relevant")
        relevant = True
    return {"relevant": relevant}
```

Hata durumunda soruyu geçiren `except`'i koru: kapı maliyet içindir, güvenlik önlemi değildir. Grafın geri kalanı
değişmez. Karar modelleriyle ilgili bağımsız karşılaştırmaların sonuçları karışık; geçmeden önce gecikmeyi ve
doğruluğu kendi sorularınla ölç.

### Önerilen açık kaynak seçenek: Cloudflare Clef

[Clef](https://huggingface.co/Cloudflare/clef) (27B) ve [Clef-flash](https://huggingface.co/Cloudflare/clef-flash)
(9B), Cloudflare'in Apache-2.0 lisanslı, Qwen3.5 üzerine eğitilmiş açık ağırlıklı karar modelleridir. Bir durum ve
tipli sorular alırlar, tek seferde her seçenek için olasılık döndürürler. API'leri Jev'in `POST /v1/systemone`'ıyla
uyumludur; yani `gate()` kodu Jev'i de çağırsan, Clef'i kendin de çalıştırsan aynı kalır.

SGLang ile kendin çalıştırabilirsin (model kartındaki komut, NVIDIA GPU gerekir) ya da Cloudflare Workers AI'daki
barındırılan sürümü kullanabilirsin:

```bash
docker run --gpus all --shm-size 32g --ipc=host -p 127.0.0.1:30000:30000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  lmsysorg/sglang:dev-clef sglang serve --model-path Cloudflare/clef-flash --host 0.0.0.0 --port 30000
```

İlgi kontrolü tek bir doğru/yanlış (`noul`) sorusudur:

```bash
curl http://localhost:30000/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "Cloudflare/clef-flash",
  "state": "human: What is the hotel limit for business travel?",
  "questions": {"relevant": {"type": "noul",
    "instructions": "Could this be answered from the Northwind Labs employee handbook, or is it a follow-up to such a question?"}}
}'
```

`answers` içinden `relevant` için `true` olasılığını oku ve `gate()` içinde eşiğinle karşılaştır.
Hangi boyut: kapı aslında bir "kapsam dışı mı?" kontrolüdür. Cloudflare'in kendi bildirdiği Decision Index
ölçümünde CLINC150+OOS'ta Clef 97.4, Clef-flash 66.8 almış. Doğruluk gecikmeden önemliyse Clef ile başla ve ikisini de
kendi sorularınla ölç.

## Değerlendirme

`scripts/eval.py`, çalışan uygulamayı cevabı bilinen sorulardan oluşan bir altın sete (golden set) karşı puanlar;
böylece bir değişikliği elle seçilmiş birkaç soruyla değil, sayılarla değerlendirirsin. `data/eval/sample.jsonl` örnek
el kitabını kapsar: yedi belgenin hepsine yayılan 28 konuyla ilgili soru (bazıları iki belge gerektirir, bazıları
belgelerdeki kelimeleri kullanmaz, beşi Türkçe) ve 6 konu dışı soru.

```bash
uv run --env-file .env python -m scripts.eval data/eval/sample.jsonl                    # arama + cevaplar
uv run --env-file .env python -m scripts.eval data/eval/sample.jsonl --retrieval-only   # yalnızca /search, LLM maliyeti yok
uv run --env-file .env python -m scripts.eval data/eval/sample.jsonl --k 8 --out results.json
```

Her soru için bir satır ve bir özet yazar; `--out` her cevabı, atfı ve puanı JSON olarak kaydeder. Her soru `eval`
kullanıcısıyla (`--user`) yeni bir sohbette çalışır; böylece kendi sohbet listene ve hafızana karışmaz.

| Metrik | Kaynak | Anlamı |
| --- | --- | --- |
| hit@k | `/search` | İlk k sonuçta beklenen belgelerden en az birinin bulunduğu soruların oranı |
| MRR | `/search` | Beklenen ilk belgenin 1/sırasının ortalaması (1.0 = hep ilk sırada) |
| recall@k | `/search` | Beklenen belgelerden ilk k sonuçta bulunanların oranı (iki belgeli sorularda önemli) |
| kapı doğruluğu | `/ask` | Kapının doğru karar verdiği soruların oranı; konu dışı precision ve recall, gerçek soruları mı engellediğini yoksa sohbeti mi geçirdiğini gösterir |
| bilgi recall | `/ask` | `answer_contains` bilgilerinden cevapta geçenlerin oranı (büyük/küçük harf duyarsız; `a\|b` ikisinden birini kabul eder) |
| atıf precision / recall | `/ask` | Atıf yapılan belgelerden beklenenlerin / beklenen belgelerden atıf yapılanların oranı |
| doğrulanmamış | `/ask` | Getirilen hiçbir pasajla eşleşmeyen en az bir atıf içeren cevapların oranı |
| gecikme p50 / p95 | `/ask` | Uçtan uca cevap süresi |

Kapının engellediği konuyla ilgili bir soru, bilgi ve atıf açısından ıskalanmış sayılır. Düşük puanlar çalışmayı
başarısız saymaz (çıkış kodu 1, isteklerin başarısız olduğu anlamına gelir); CI için `--min-hit-rate`,
`--min-fact-recall` ve `--min-gate-accuracy` eşiğin altında çıkış kodunu 3 yapar.

Sayılar sohbet ve embedding modeline bağlıdır, yani bir benchmark değildir: aynı altın sette kurulumları
karşılaştırmak için kullan — parça boyutu ve `TOP_K` (`app/config.py`; parçalamayı değiştirince yeniden yükle), başka
bir embedding modeli ya da sorgu öneki, daha ucuz bir `GATE_MODEL` ya da kapıda bir karar modeli, yeniden yazılmış bir
system prompt. Yalnızca arama çalıştırmaları hızlı ve ücretsizdir; aramayı önce bunlarla ayarla. Bilgi eşleştirme
basit bir alt dize kontrolüdür ve farklı ifade edilmiş doğru bir cevap ıskalanmış sayılabilir; bir düşüşe güvenmeden
önce başarısız satırları oku.

Kendi belgelerin için aynı alanlarla, her satırda bir soru olan bir JSONL dosyası yaz (`notes` isteğe bağlı):

```json
{"id": "izin-1", "question": "Yeni çalışanlar kaç gün izin alıyor?", "relevant": true, "sources": ["leave-policy.md"], "answer_contains": ["22"]}
{"id": "konu-disi-1", "question": "Bahar hakkında bir haiku yaz.", "relevant": false}
```

`sources`, yüklendikleri şekliyle kaynak adlarıdır (göreli yollar).

## Ayarlar

| Değişken | Varsayılan | Amaç |
| --- | --- | --- |
| `LITELLM_MASTER_KEY` | — (zorunlu) | Uygulama ile gateway arasındaki ortak anahtar |
| `INGEST_KEY` | — | `POST /ingest` ve `DELETE /documents/{id}` için Bearer anahtarı; boşsa ikisi de kapalı |
| `DEEPSEEK_API_KEY` | — | `litellm.yaml`'ın kullandığı sağlayıcı anahtarı |
| `KB_TOPIC` | Northwind Labs el kitabı | Bilgi tabanının tek satırlık tanımı |
| `CHAT_MODEL` / `GATE_MODEL` | `chat` / `chat` | Agent ve kapı için gateway takma adları |
| `EMBED_MODEL` / `EMBED_DIM` | `embedding` / `1024` | Embedding takma adı ve vektör boyutu |
| `EMBED_QUERY_PREFIX` | Qwen3 talimatı | Yalnızca arama sorgularının başına eklenir |
| `EMBED_BATCH` | `64` | Yükleme sırasında embedding isteği başına parça sayısı |
| `RERANK_MODEL` | — (kapalı) | Reranker'ın gateway takma adı (örneği `litellm.yaml`'da) |
| `COLLECTION` | `docs` | Parçaların tutulduğu Qdrant koleksiyonu |
| `LITELLM_URL` / `QDRANT_URL` | `localhost:4000` / `localhost:6333` | Servis adresleri |
| `DB_PATH` | `app.db` | Sohbet geçmişi ve checkpoint'ler için SQLite dosyası |
| `MEM0_DIR` | `.mem0` | mem0'ın yerel geçmiş veritabanı ve ayar dosyası |

Parça boyutu, top-k ve sıkıştırma eşikleri `app/config.py` içinde sabittir.

## API

| Metot | Yol | Açıklama |
| --- | --- | --- |
| `POST` | `/ask` | `{question, user_id, thread_id?}` → `{answer, sources, unverified, thread_id, relevant}`; o sohbet zaten cevaplanıyorsa `409` |
| `POST` | `/ingest` | `Authorization: Bearer $INGEST_KEY` ile `{text, source, metadata?}` → `{chunks}` |
| `GET` | `/search?q=&k=&source=` | Yalnızca arama (hibrit, açıksa rerank'li), LLM yok — parçalamayı ayarlamak için; `source` (tekrarlanabilir) belgeye göre filtreler |
| `GET` | `/documents/{doc_id}` | Bir kaynağın tam metni ve metadata'sı |
| `DELETE` | `/documents/{doc_id}` | Bir kaynağı (parçaları ve tam metniyle) siler, `/ingest` ile aynı Bearer anahtarı → `204`; bilinmiyorsa `404` |
| `GET` | `/users/{user}/conversations` | Sohbet listesi (cevaplanırken `pending`) |
| `GET` | `/users/{user}/conversations/{id}` | Kaynaklarıyla birlikte mesajlar |
| `GET` | `/users/{user}/conversations/{id}/state` | Agent tarafındaki state: sıkıştırma özeti ve tutulan mesajlar |
| `GET` | `/memories/{user}` | mem0'ın kullanıcı hakkında hatırladıkları |

## Proje yapısı

```
app/
  main.py         FastAPI uygulaması, lifespan, uçlar, arka plan sıkıştırma/budama
  agent.py        LangGraph grafı: gate → recall → agent ⇄ tools → remember; istemler; sıkıştırma
  citations.py    atıf eşleme ve numaralandırma (kendi testiyle)
  chunking.py     karakter konumlu, cümle bazlı parçalama (kendi testiyle)
  vectorstore.py  Qdrant: hibrit (dense + sparse) parça araması, isteğe bağlı rerank, tam belgeler
  memory.py       aynı gateway ve Qdrant üzerinde mem0 uzun vadeli hafıza
  llm.py          gateway için sohbet, embedding ve rerank istemcileri
  history.py      arayüz için SQLite sohbet geçmişi
  config.py       ortam değişkenlerinden ayarlar
  static/         sohbet sayfası, kaynak sayfası, ortak tema
scripts/ingest.py bir klasörü (.md, .txt, .pdf, .docx, .json) POST /ingest ile yükler
scripts/eval.py   arama ve cevapları bir altın sete karşı puanlar
data/sample/      demoda kullanılan kurgusal çalışan el kitabı
data/eval/        örnek el kitabı için altın set soruları
litellm.yaml      takma adlar → sağlayıcılar
docker-compose.yml Qdrant + LiteLLM
```

## Geliştirme

```bash
uv run pytest                      # LiteLLM/Ollama/Qdrant gerekmez
uvx ruff check . && uvx ruff format --check .
```

## Sınırlamalar

- **Giriş, kimlik doğrulama değildir.** Kullanıcı adı yalnızca sohbet listesini ve hafızayı ayırır; adı bilen herkes o
  kullanıcının sohbetlerini ve hafızasını okuyabilir. localhost dışına açmadan önce önüne gerçek bir kimlik doğrulama koy.
- **Tek süreç.** Devam eden işlerin durumu (`active`, arka plan görevleri) bellekte; tek uvicorn worker'ı çalıştır.
- Kapanış anında hâlâ süren bir mem0 yazımı kaybolur.
- Regex cümle bölücü kısaltmalarda ("Dr. Smith") yanlış bölebilir; önemliyse pysbd/nltk kullan.
- Sözcüksel eşleşmede kök bulma (stemming) yok: çekimli biçimler (Türkçe ekler, İngilizce çoğullar) yalnızca dense
  vektör üzerinden eşleşir.
- PDF'den yalnızca metin çıkarılır: OCR yok; çok sütunlu sayfalar ya da tablolar karışık sırada çıkabilir.
- Akıl yürüten (reasoning) modeller zorunlu `tool_choice`'u reddedebildiği için kapı JSON modu kullanır.

## Lisans

[MIT](LICENSE)
