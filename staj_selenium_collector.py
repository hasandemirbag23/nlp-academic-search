import os
import time
import sqlite3
import logging
import random
import re
import requests
import psutil
import undetected_chromedriver as uc
from bs4 import BeautifulSoup
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

def safe_del(self):
    try:
        self.quit()
    except Exception:
        pass

uc.Chrome.__del__ = safe_del

PDF_DIR = os.path.abspath("indirilen_pdf_deposu")
DB_NAME = "akademik_veri.sqlite3"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    handlers=[
        logging.FileHandler("akademik_scraper.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

def pdf_klasorunu_garantile():
    if not os.path.exists(PDF_DIR):
        os.makedirs(PDF_DIR, exist_ok=True)
        logging.warning(f"[SİSTEM] PDF deposu bulunamadı, yeniden oluşturuldu: {PDF_DIR}")

pdf_klasorunu_garantile()

def arka_plan_chrome_temizle():
    for proc in psutil.process_iter(['name']):
        try:
            if proc.info['name'] and any(x in proc.info['name'].lower() for x in ['chrome', 'chromedriver']):
                proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    logging.info("[SİSTEM] Arka plandaki yetim Chrome süreçleri temizlendi.")

def internet_var_mi():
    test_adresleri = [
        "https://www.google.com",
        "https://search.trdizin.gov.tr",
        "https://1.1.1.1"
    ]
    for url in test_adresleri:
        try:
            requests.get(url, timeout=2)
            return True
        except (requests.ConnectionError, requests.Timeout):
            continue
    return False

def veritabani_hazirla():
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS makaleler (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                yayin_id TEXT,
                doi TEXT,
                baslik TEXT,
                ozet TEXT,
                yazarlar TEXT,
                yayin_yili TEXT,
                dergi_adi TEXT,
                pdf_dosya_yolu TEXT,
                anahtar_kelimeler TEXT,
                konular TEXT
            )
        ''')
        try:
            cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_yayin_id ON makaleler(yayin_id)")
        except Exception:
            pass
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS kuyruk (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                yayin_id TEXT UNIQUE,
                url TEXT,
                durum TEXT DEFAULT 'PENDING',
                deneme_sayisi INTEGER DEFAULT 0
            )
        ''')
        conn.commit()
    logging.info("[VERİTABANI] Veritabanı ve kuyruk yapıları doğrulandı.")

def veritabanina_on_kayit_veya_kontrol(data):
    yayin_id = data.get('yayin_id')
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT id, pdf_dosya_yolu FROM makaleler WHERE yayin_id = ?", (yayin_id,))
            row = cursor.fetchone()
            if row:
                record_id, pdf_path = row
                if pdf_path and pdf_path != 'PENDING' and os.path.exists(pdf_path):
                    logging.info(f"[VERİTABANI] '{str(data.get('baslik', ''))[:25]}...' zaten kayıtlı.")
                    return record_id, False
                else:
                    logging.warning(f"[KESİNTİ TESPİTİ] '{str(data.get('baslik', ''))[:25]}...' kaydı var ama PDF yok. Tekrar indiriliyor.")
                    return record_id, True
            cursor.execute('''
                INSERT INTO makaleler
                (yayin_id, doi, baslik, ozet, yazarlar, yayin_yili, dergi_adi, pdf_dosya_yolu, anahtar_kelimeler, konular)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
            ''', (
                yayin_id,
                data.get('doi'),
                data.get('baslik'),
                data.get('ozet'),
                data.get('yazarlar'),
                data.get('yayin_yili'),
                data.get('dergi_adi'),
                data.get('anahtar_kelimeler'),
                data.get('konular')
            ))
            conn.commit()
            yeni_id = cursor.lastrowid
            logging.info(f"[VERİTABANI] Yeni makale ön kaydı oluşturuldu. ID: {yeni_id}")
            return yeni_id, True
        except Exception as e:
            logging.error(f"[VERİTABANI] Ön kayıt hatası: {e}")
            return None, False

def pdf_dosya_yolunu_guncelle(record_id, pdf_path):
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE makaleler SET pdf_dosya_yolu = ? WHERE id = ?", (pdf_path, record_id))
        conn.commit()
    logging.info(f"[VERİTABANI] ID {record_id} için dosya yolu güncellendi: {pdf_path}")

def api_uzerinden_kuyruk_doldur(sorgu, hedef_adet=100):
    veritabani_hazirla()
    logging.info(f"[KUYRUK] '{sorgu}' sorgusu için makaleler aranıyor... Hedef: {hedef_adet}")
    eklenen_adet = 0
    limit = 100
    sayfa = 1
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        while eklenen_adet < hedef_adet:
            try:
                api_url = (
                    f"https://search.trdizin.gov.tr/api/defaultSearch/publication/"
                    f"?q={sorgu}&order=publicationYear-DESC&page={sayfa}&limit={limit}"
                )
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                    "Accept": "application/json, text/plain, */*",
                    "Referer": "https://search.trdizin.gov.tr/"
                }
                response = requests.get(api_url, headers=headers, timeout=15)
                if response.status_code in [429, 403]:
                    bekleme = random.randint(30, 60)
                    logging.warning(f"[KUYRUK] Hız limiti ({response.status_code}). {bekleme}s bekleniyor...")
                    time.sleep(bekleme)
                    continue
                if response.status_code != 200:
                    logging.warning(f"[KUYRUK] API Hatası: Sayfa {sayfa}, Durum {response.status_code}")
                    break
                data = response.json()
                records = data.get("hits", {}).get("hits", [])
                if not records:
                    logging.info("[KUYRUK] API'de daha fazla sonuç kalmadı.")
                    break
                for record in records:
                    if eklenen_adet >= hedef_adet:
                        break
                    yayin_id = record.get("_id")
                    if yayin_id:
                        detay_url = f"https://search.trdizin.gov.tr/tr/yayin/detay/{yayin_id}/"
                        try:
                            cursor.execute(
                                "INSERT INTO kuyruk (yayin_id, url, durum) VALUES (?, ?, 'PENDING')",
                                (yayin_id, detay_url)
                            )
                            eklenen_adet += 1
                        except sqlite3.IntegrityError:
                            pass
                conn.commit()
                logging.info(f"[KUYRUK] Sayfa {sayfa} işlendi. Yeni eklenen: {eklenen_adet}/{hedef_adet}")
                sayfa += 1
                time.sleep(random.uniform(3.0, 6.0))
            except Exception as e:
                logging.error(f"[KUYRUK] API hatası: {e}")
                break
    return eklenen_adet

def find_key_value(obj, target_key):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() == target_key.lower():
                return v
            res = find_key_value(v, target_key)
            if res is not None:
                return res
    elif isinstance(obj, list): 
        for item in obj:
            res = find_key_value(item, target_key)
            if res is not None:
                return res
    return None

def serialize_value(val):
    if not val:
        return ""
    if isinstance(val, list):
        serialized = []
        for item in val:
            if isinstance(item, dict):
                for k in ['name', 'fullName', 'fullname', 'text', 'value', 'keyword', 'subject', 'label', 'term']:
                    if k in item and item[k]:
                        serialized.append(str(item[k]).strip())
                        break
                else:
                    for k, v in item.items():
                        if isinstance(v, str) and v:
                            serialized.append(v.strip())
                            break
            else:
                serialized.append(str(item).strip())
        return ", ".join([x for x in serialized if x])
    return str(val).strip()

def makale_verisini_ayikla(driver, yayin_id):
    metadata = {'yayin_id': yayin_id}
    try:
        api_url = f"https://search.trdizin.gov.tr/api/public/yayin/detay/{yayin_id}"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        res = requests.get(api_url, headers=headers, timeout=8)
        if res.status_code == 200:
            json_data = res.json()
            source_data = find_key_value(json_data, '_source') or json_data
            keywords = serialize_value(
                find_key_value(source_data, 'keywords') or find_key_value(source_data, 'keyword')
            )
            subjects = serialize_value(
                find_key_value(source_data, 'subjects')
                or find_key_value(source_data, 'subject')
                or find_key_value(source_data, 'subjectList')
            )
            ozet = serialize_value(
                find_key_value(source_data, 'abstract')
                or find_key_value(source_data, 'abstractTr')
                or find_key_value(source_data, 'summary')
            )
            baslik = serialize_value(
                find_key_value(source_data, 'title') or find_key_value(source_data, 'titleTr')
            )
            doi = serialize_value(find_key_value(source_data, 'doi'))
            year_val = find_key_value(source_data, 'publicationYear') or find_key_value(source_data, 'year')
            yayin_yili = None
            if year_val:
                try: yayin_yili = int(str(year_val)[:4])
                except: pass
            journal_val = find_key_value(source_data, 'journal')
            dergi_adi = (
                journal_val.get('title') or journal_val.get('name')
                if isinstance(journal_val, dict)
                else serialize_value(journal_val)
            )
            yazarlar = serialize_value(
                find_key_value(source_data, 'authors') or find_key_value(source_data, 'author')
            )
            if keywords or subjects or ozet:
                metadata.update({
                    'baslik': baslik or driver.title,
                    'doi': doi or "Belirtilmemiş",
                    'ozet': ozet or "Özet bulunamadı.",
                    'yazarlar': yazarlar or "Belirtilmemiş",
                    'yayin_yili': yayin_yili or "Belirtilmedi",
                    'dergi_adi': dergi_adi or "Belirtilmemiş",
                    'anahtar_kelimeler': keywords or "Belirtilmemiş",
                    'konular': subjects or "Belirtilmemiş",
                })
                logging.info(f"[API] Makale Public API'den çekildi: ID {yayin_id}")
                return metadata
    except Exception as api_err:
        logging.warning(f"[API] Çekilemedi, DOM kazımaya geçiliyor: {api_err}")

    html = driver.page_source
    soup = BeautifulSoup(html, 'html.parser')

    def get_meta(names):
        for n in names:
            tag = soup.find('meta', {'name': n}) or soup.find('meta', {'property': n})
            if tag and tag.get('content'):
                return tag['content'].strip()
        return None

    def baslik_eslesiyor_mu(metin, header_text):
        metin = metin.strip()
        ht = header_text.strip()
        if len(metin) < len(ht):
            return False
        if not metin.lower().startswith(ht.lower()):
            return False
        sonrasi = metin[len(ht):]
        return not sonrasi or sonrasi[0] in ' :\t\n.,;-'

    def extract_section_elements(header_text, next_headers):
        header_node = soup.find(
            lambda tag: tag.name in ['strong', 'span', 'b', 'div', 'h4', 'h5', 'p']
            and tag.get_text() and baslik_eslesiyor_mu(tag.get_text(), header_text)
        )
        if not header_node:
            header_node = soup.find(
                string=lambda t: t and baslik_eslesiyor_mu(t, header_text)
            )
            if header_node:
                header_node = header_node.parent
        if not header_node:
            return None
        if any(h in header_text.lower() for h in ["anahtar kelimeler", "konular"]):
            keywords_list = []
            try:
                js = """
                var headerText = arguments[0].toLowerCase();
                var nextHeaders = arguments[1].map(function(h) { return h.toLowerCase(); });
                var walker = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT, null, false);
                var headerEl = null, nextHeaderEl = null, node;
                while (node = walker.nextNode()) {
                    var direct = Array.from(node.childNodes)
                        .filter(function(n) { return n.nodeType === 3; })
                        .map(function(n) { return n.textContent.trim(); })
                        .join('').trim().toLowerCase();
                    var directClean = direct.replace(/[\\s:]+$/, '').replace(/^[\\s:]+/, '');
                    if (!headerEl && (directClean === headerText || direct.startsWith(headerText + ' ') || direct.startsWith(headerText + ':'))) {
                        headerEl = node;
                    } else if (headerEl && !nextHeaderEl) {
                        for (var i = 0; i < nextHeaders.length; i++) {
                            var nh = nextHeaders[i];
                            var nhClean = nh.replace(/[\\s:]+$/, '');
                            if (directClean === nhClean || direct.startsWith(nh + ' ') || direct.startsWith(nh + ':')) {
                                nextHeaderEl = node;
                                break;
                            }
                        }
                    }
                    if (nextHeaderEl) break;
                }
                if (!headerEl) return [];
                var results = [];
                document.querySelectorAll('.card-button').forEach(function(btn) {
                    if (!(headerEl.compareDocumentPosition(btn) & 4)) return;
                    if (nextHeaderEl && (nextHeaderEl.compareDocumentPosition(btn) & 4)) return;
                    var txt = btn.textContent.trim();
                    if (txt) results.push(txt);
                });
                return results;
                """
                keywords_list = driver.execute_script(js, header_text, next_headers) or []
            except Exception as js_err:
                logging.debug(f"[BUTON-JS] {js_err}")
            if keywords_list:
                logging.info(f"[BUTON] '{header_text}' için {len(keywords_list)} etiket bulundu.")
                return ", ".join(keywords_list)
        container = header_node.find_parent(['div', 'section', 'article']) or header_node.parent
        full_text = container.get_text(separator="\n", strip=True)
        lines = full_text.split('\n')
        found = False
        target_lines = []
        for line in lines:
            if baslik_eslesiyor_mu(line, header_text):
                found = True
                clean_line = re.sub(
                    re.escape(header_text), "", line, flags=re.IGNORECASE, count=1
                ).strip(':.-： ')
                if clean_line:
                    target_lines.append(clean_line)
                continue
            if found:
                if any(baslik_eslesiyor_mu(line, h) for h in next_headers):
                    break
                target_lines.append(line.strip())
        val = " ".join(target_lines).strip()
        return val if len(val) > 2 else None

    baslik = None
    h1_tag = soup.find('h1') or soup.find('h2')
    if h1_tag:
        baslik = h1_tag.get_text(strip=True)
    if not baslik or len(baslik) < 5:
        baslik = get_meta(['citation_title', 'DC.title', 'DC.Title']) or driver.title

    ozet = extract_section_elements("Öz", ["Anahtar Kelimeler", "Konular", "Tam Metin", "İlk indeks tarihi"])
    if not ozet:
        ozet = get_meta(['citation_abstract', 'DC.description', 'description', 'DCTERMS.abstract']) or "Özet bulunamadı."

    yazarlar = "Belirtilmemiş"
    found_authors = []
    for link in soup.find_all('a', href=lambda href: href and "yazar/detay/" in href):
        text = link.get_text(strip=True)
        if text:
            found_authors.append(text)
    if found_authors:
        yazarlar = ", ".join(list(set(found_authors)))
    else:
        yazarlar = get_meta(['citation_author', 'DC.creator', 'citation_authors']) or "Belirtilmemiş"

    doi = get_meta(['citation_doi', 'DC.identifier']) or "Belirtilmemiş"

    yayin_yili = None
    pub_date = get_meta(['citation_publication_date', 'citation_date', 'DC.date'])
    if pub_date:
        try: yayin_yili = int(pub_date[:4])
        except: pass

    anahtar_kelimeler = extract_section_elements(
        "Anahtar Kelimeler",
        ["Konular", "Tam Metin", "İlk indeks tarihi", "Belge Türü", "Keywords"]
    ) or "Belirtilmemiş"

    anahtar_konular = extract_section_elements(
        "Konular",
        ["Tam Metin", "İlk indeks tarihi", "Belge Türü", "Özet", "Yazar", "Anahtar Kelimeler", "Subjects"]
    ) or "Belirtilmemiş"

    metadata.update({
        'baslik': baslik,
        'doi': doi,
        'ozet': ozet,
        'yazarlar': yazarlar,
        'yayin_yili': yayin_yili or "Belirtilmedi",
        'dergi_adi': get_meta(['citation_journal_title', 'citation_publisher']) or "Belirtilmemiş",
        'anahtar_kelimeler': anahtar_kelimeler,
        'konular': anahtar_konular
    })
    return metadata

def yeni_indirilen_dosyayi_id_ile_isimlendir_ve_bekle(pdf_dir, record_id, baslangic_dosyalari, timeout=60):
    start_time = time.time()
    yeni_dosya_adi = f"{record_id}.pdf"
    hedef_yol = os.path.join(pdf_dir, yeni_dosya_adi)
    son_boyut = -1
    son_degisim = time.time()
    logging.info(f"[İNDİRME] ID {record_id} için bekleniyor...")
    while time.time() - start_time < timeout:
        pdf_klasorunu_garantile()
        try:
            mevcut = set(os.listdir(pdf_dir))
        except FileNotFoundError:
            pdf_klasorunu_garantile()
            mevcut = set()
        yeni = {f for f in (mevcut - baslangic_dosyalari) if f != yeni_dosya_adi}
        if yeni:
            aday = list(yeni)[0]
            aday_yol = os.path.join(pdf_dir, aday)
            if aday.endswith((".crdownload", ".tmp", ".part")):
                try:
                    boyut = os.path.getsize(aday_yol)
                    if boyut != son_boyut:
                        son_boyut = boyut
                        son_degisim = time.time()
                    elif time.time() - son_degisim > 15:
                        logging.warning("[İNDİRME] Dosya büyümüyor — indirme kilitlendi!")
                        break
                except OSError:
                    pass
                time.sleep(1)
                continue
            if aday.endswith(".pdf"):
                if os.path.exists(hedef_yol):
                    try: os.remove(hedef_yol)
                    except: pass
                try:
                    os.rename(aday_yol, hedef_yol)
                    logging.info(f"[İNDİRME] Dosya adlandırıldı: {hedef_yol}")
                    return hedef_yol
                except Exception as e:
                    logging.error(f"[İNDİRME] Adlandırma hatası: {e}")
                    return aday_yol
        time.sleep(1)
    logging.warning("[İNDİRME] Zaman aşımı veya kilitlenme!")
    return None

def tarayici_baslat():
    pdf_klasorunu_garantile()
    options = uc.ChromeOptions()
    options.add_argument("--disable-background-timer-throttling")
    options.add_argument("--disable-backgrounding-occluded-windows")
    options.add_argument("--disable-renderer-backgrounding")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1920,1080")
    options.add_argument("--disable-popup-blocking")
    prefs = {
        "download.default_directory": PDF_DIR,
        "download.prompt_for_download": False,
        "plugins.always_open_pdf_externally": True
    }
    options.add_experimental_option("prefs", prefs)
    CHROME_SURUMU = 150
    logging.info(f"[SİSTEM] Tarayıcı başlatılıyor (versiyon: {CHROME_SURUMU})...")
    try:
        driver = uc.Chrome(options=options, version_main=CHROME_SURUMU)
        try: driver.maximize_window()
        except: pass
        return driver
    except Exception as e:
        logging.error(f"[SİSTEM] Sürücü hatası, kalıntılar temizlenip tekrar deneniyor: {e}")
        try:
            driver = uc.Chrome(options=options, version_main=CHROME_SURUMU, patcher_force_close=True)
            try: driver.maximize_window()
            except: pass
            return driver
        except Exception as critical_err:
            logging.critical(f"[SİSTEM KESİNTİSİ] Tarayıcı başlatılamadı: {critical_err}")
            raise critical_err

INFRA_HATA_KALIPLARI = [
    'invalid session id', 'disconnected', 'timeout',
    'connection', 'refused', 'aborted', 'unreachable',
    'no such window', 'chrome not reachable', 'failed to receive',
    'err_internet_disconnected', 'err_network_changed',
    'session deleted', 'target window already closed'
]

def infra_hatasi_mi(e):
    error_str = str(e).lower()
    return any(k in error_str for k in INFRA_HATA_KALIPLARI)

def tek_makale_isleme_pipeline(driver, url, yayin_id):
    try:
        logging.info(f"[İŞLEM] Açılıyor: {url}")
        driver.get(url)
        metadata = makale_verisini_ayikla(driver, yayin_id)
        record_id, indirilmeli_mi = veritabanina_on_kayit_veya_kontrol(metadata)
        if record_id is None:
            logging.error(f"[İŞLEM] Ön kayıt başarısız. Yayin ID: {yayin_id}")
            return "FAILED"
        if not indirilmeli_mi:
            return "SUCCESS"
        pdf_klasorunu_garantile()
        klasor_baslangic = set(os.listdir(PDF_DIR))
        wait = WebDriverWait(driver, 10)
        try:
            tam_metin_btn = wait.until(EC.element_to_be_clickable((By.PARTIAL_LINK_TEXT, "Tam Metin")))
            tam_metin_btn.click()
            WebDriverWait(driver, 8).until(lambda d: len(d.window_handles) > 1)
        except Exception as e:
            if infra_hatasi_mi(e):
                raise e
            if not internet_var_mi():
                logging.warning(f"[KESİNTİ] Tam Metin tıklanırken internet koptu → PENDING. {yayin_id}")
                return "PENDING"
            logging.error(f"[SİSTEM] Tam Metin butonu bulunamadı veya PDF yok: {e}")
            return "FAILED"
        try:
            original_window = driver.current_window_handle
        except Exception:
            original_window = None
        selectors = [
            (By.ID, "download"),
            (By.ID, "downloadButton"),
            (By.XPATH, "//button[@title='Download']")
        ]
        MAX_PDF_DENEME = 3
        download_clicked = False
        for deneme in range(1, MAX_PDF_DENEME + 1):
            if len(driver.window_handles) > 1:
                driver.switch_to.window(driver.window_handles[-1])
                for selector in selectors:
                    try:
                        btn = WebDriverWait(driver, 10).until(EC.element_to_be_clickable(selector))
                        pdf_klasorunu_garantile()
                        btn.click()
                        download_clicked = True
                        break
                    except Exception:
                        continue
                if download_clicked:
                    break
            logging.warning(
                f"[PDF VIEWER] {deneme}/{MAX_PDF_DENEME}. deneme başarısız "
                f"(sekme kapandı veya buton yüklenemedi). ID: {record_id}"
            )
            if deneme >= MAX_PDF_DENEME:
                break
            try:
                if len(driver.window_handles) > 1:
                    driver.close()
                driver.switch_to.window(original_window or driver.window_handles[0])
            except Exception:
                try:
                    driver.switch_to.window(driver.window_handles[0])
                except Exception:
                    pass
            if not internet_var_mi():
                logging.warning(f"[KESİNTİ] PDF viewer denemesinde internet yok → PENDING.")
                return "PENDING"
            bekleme = deneme * 4
            logging.info(f"[PDF VIEWER] {bekleme}s bekleniyor, ardından 'Tam Metin' tekrar tıklanacak...")
            time.sleep(bekleme)
            try:
                tam_metin_btn = WebDriverWait(driver, 10).until(
                    EC.element_to_be_clickable((By.PARTIAL_LINK_TEXT, "Tam Metin"))
                )
                tam_metin_btn.click()
                WebDriverWait(driver, 8).until(lambda d: len(d.window_handles) > 1)
            except Exception as e:
                if infra_hatasi_mi(e):
                    raise e
                if not internet_var_mi():
                    return "PENDING"
                logging.error(f"[PDF VIEWER] Tam Metin tekrar tıklanamadı: {e}")
                return "FAILED"
        if not download_clicked:
            if not internet_var_mi():
                logging.warning(f"[KESİNTİ] İndirme butonu aranırken internet koptu → PENDING.")
                return "PENDING"
            logging.error(f"[SİSTEM] {MAX_PDF_DENEME} denemede indirme butonu bulunamadı. ID: {record_id}")
            try:
                if len(driver.window_handles) > 1:
                    driver.close()
                driver.switch_to.window(original_window or driver.window_handles[0])
            except Exception:
                pass
            return "FAILED"
        pdf_yol = yeni_indirilen_dosyayi_id_ile_isimlendir_ve_bekle(PDF_DIR, record_id, klasor_baslangic)
        try:
            if len(driver.window_handles) > 1:
                driver.close()
            driver.switch_to.window(original_window or driver.window_handles[0])
        except Exception:
            pass
        if pdf_yol:
            pdf_dosya_yolunu_guncelle(record_id, pdf_yol)
            return "SUCCESS"
        else:
            logging.warning(f"[EKSİK] ID {record_id} indirilemedi → PENDING.")
            return "PENDING"
    except Exception as e:
        if infra_hatasi_mi(e):
            raise e
        if not internet_var_mi():
            logging.warning(f"[KESİNTİ] İnternet yok → PENDING. Hata: {e}")
            return "PENDING"
        logging.error(f"[İŞLEM HATA] {yayin_id}: {e}")
        return "FAILED"

def toplu_tarama_baslat(hedef_islem_adedi=None):
    veritabani_hazirla()
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM kuyruk WHERE durum = 'PENDING'")
        kuyruk_adedi = cursor.fetchone()[0]
    if kuyruk_adedi == 0:
        logging.warning("[SİSTEM] Kuyrukta bekleyen işlem yok!")
        return
    if hedef_islem_adedi is None:
        hedef_islem_adedi = kuyruk_adedi
    logging.info(f"[SİSTEM] Toplu tarama başlatılıyor. Hedef: {hedef_islem_adedi}")
    islenen_adet = 0
    driver = None
    while islenen_adet < hedef_islem_adedi:
        if not internet_var_mi():
            logging.warning("[BAĞLANTI] İnternet kesildi! Tarayıcı kapatılıyor, bekleniyor...")
            if driver:
                try: driver.quit()
                except: pass
                driver = None
            while not internet_var_mi():
                time.sleep(10)
            logging.info("[BAĞLANTI] İnternet tekrar geldi!")
            arka_plan_chrome_temizle()
        if driver is None:
            arka_plan_chrome_temizle()
            try:
                driver = tarayici_baslat()
            except Exception as init_err:
                logging.error(f"[SİSTEM] Tarayıcı başlatılamadı, 10s sonra tekrar: {init_err}")
                time.sleep(10)
                continue
        with sqlite3.connect(DB_NAME) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, yayin_id, url FROM kuyruk WHERE durum = 'PENDING' LIMIT 1")
            row = cursor.fetchone()
        if not row:
            break
        kuyruk_id, yayin_id, url = row
        if islenen_adet > 0 and islenen_adet % 15 == 0:
            logging.info("[SİSTEM] Bellek temizliği — tarayıcı yeniden başlatılıyor...")
            try: driver.quit()
            except: pass
            arka_plan_chrome_temizle()
            driver = tarayici_baslat()
        try:
            sonuc = tek_makale_isleme_pipeline(driver, url, yayin_id)
        except Exception as crash_err:
            logging.error(f"[SÜRÜCÜ ÇÖKTÜ / ELLE KAPATILDI] Oturum kaybedildi → PENDING kalıyor. Hata: {crash_err}")
            sonuc = "PENDING"
            try: driver.quit()
            except: pass
            driver = None
        MAX_QUEUE_DENEME = 3
        with sqlite3.connect(DB_NAME) as conn:
            cursor = conn.cursor()
            if sonuc == "PENDING":
                cursor.execute("UPDATE kuyruk SET deneme_sayisi = deneme_sayisi + 1 WHERE id = ?", (kuyruk_id,))
                cursor.execute("SELECT deneme_sayisi FROM kuyruk WHERE id = ?", (kuyruk_id,))
                row = cursor.fetchone()
                deneme_sayisi = row[0] if row else 0
                if deneme_sayisi >= MAX_QUEUE_DENEME:
                    sonuc = "FAILED"
                    logging.error(
                        f"[SİSTEM] yayin_id {yayin_id} {MAX_QUEUE_DENEME} denemede de tamamlanamadı → FAILED olarak işaretlendi."
                    )
            cursor.execute("UPDATE kuyruk SET durum = ? WHERE id = ?", (sonuc, kuyruk_id))
            conn.commit()
        logging.info(f"[SONUÇ] {islenen_adet + 1}/{hedef_islem_adedi} → {sonuc} | yayin_id: {yayin_id}")
        islenen_adet += 1
        time.sleep(random.uniform(2.5, 5.0))
    if driver:
        try: driver.quit()
        except: pass
    arka_plan_chrome_temizle()
    logging.info(f"[SİSTEM] Tarama tamamlandı. İşlenen: {islenen_adet}")

if __name__ == "__main__":
    veritabani_hazirla()
    ARAMA_SORGULARI = [
        "eğitim"
    ]
    HEDEF_BUFFER = 1000
    ISLEM_ADEDI = 1000
    logging.info(f"[SİSTEM] Kuyruk buffer kontrolü: hedef {HEDEF_BUFFER} PENDING...")
    for sorgu in ARAMA_SORGULARI:
        with sqlite3.connect(DB_NAME) as conn:
            bekleyen = conn.execute("SELECT COUNT(*) FROM kuyruk WHERE durum='PENDING'").fetchone()[0]
        if bekleyen >= HEDEF_BUFFER:
            logging.info(f"[SİSTEM] Buffer dolu ({bekleyen}). API çağrısı atlanıyor.")
            break
        kalan = HEDEF_BUFFER - bekleyen
        logging.info(f"[SİSTEM] Bekleyen: {bekleyen}/{HEDEF_BUFFER}. '{sorgu}' ile {kalan} adet ekleniyor...")
        api_uzerinden_kuyruk_doldur(sorgu=sorgu, hedef_adet=kalan)
    with sqlite3.connect(DB_NAME) as conn:
        nihai = conn.execute("SELECT COUNT(*) FROM kuyruk WHERE durum='PENDING'").fetchone()[0]
    logging.info(f"[BAŞLANGIÇ] Kuyrukta {nihai} adet PENDING makale var. {ISLEM_ADEDI} tanesi işlenecek.")
    if nihai > 0:
        toplu_tarama_baslat(hedef_islem_adedi=ISLEM_ADEDI)
