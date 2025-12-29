import re
import string
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Initialize Sastrawi Stemmer
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# Slang Dictionary
SLANG_DICT = {
    "yg": "yang", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "tdk": "tidak",
    "bgs": "bagus", "bagusss": "bagus", "thx": "terima kasih", "makasih": "terima kasih",
    "sy": "saya", "aku": "saya", "kamu": "anda", "lu": "anda", "gw": "saya",
    "utk": "untuk", "dgn": "dengan", "dlm": "dalam", "bgt": "banget", "lelet": "lambat",
    "cepet": "cepat", "kpn": "kapan", "krn": "karena", "jd": "jadi", "jgn": "jangan",
    "sdh": "sudah", "blm": "belum", "dr": "dari", "buka": "buka", "tqp": "terima kasih",
    "brg": "barang", "gan": "juragan", "sis": "kakak", "kakk": "kakak", "bos": "bos",
    "ori": "asli", "kw": "palsu", "murmer": "murah", "mantul": "mantap", "mantav": "mantap",
    "jos": "bagus", "ok": "oke", "oke": "oke", "sip": "oke", "sipp": "oke",
    "recommended": "rekomendasi", "recomended": "rekomendasi", "kurleb": "kurang lebih",
    "admin": "admin", "chat": "chat", "respon": "respon", "wa": "whatsapp",
    "ig": "instagram", "fb": "facebook", "olshop": "toko online", "cod": "bayar ditempat",
    "ready": "tersedia", "po": "preorder", "kirim": "kirim", "gojek": "ojek online",
    "grab": "ojek online", "jne": "kurir", "jnt": "kurir", "sicepat": "kurir",
    "anteraja": "kurir", "tiki": "kurir", "pos": "kurir", "wahana": "kurir",
    "ninja": "kurir", "lion": "kurir", "rex": "kurir", "paket": "paket",
    "ongkir": "ongkos kirim", "resi": "nomor resi", "retur": "kembali",
    "refund": "kembali dana", "komplain": "keluhan", "garansi": "jaminan",
    "diskon": "potongan harga", "promo": "promosi", "voucher": "kupon",
    "cashback": "uang kembali", "freeongkir": "gratis ongkir", "gratis": "cuma-cuma",
    "bonus": "hadiah", "gift": "hadiah", "beli": "beli", "jual": "jual",
    "toko": "toko", "belanja": "belanja", "order": "pesan", "pesen": "pesan",
    "pesan": "pesan", "bayar": "bayar", "transfer": "transfer", "tf": "transfer",
    "atm": "anjungan tunai mandiri", "bank": "bank", "kredit": "kredit",
    "debit": "debit", "saldo": "saldo", "topup": "isi ulang", "akun": "akun",
    "password": "kata sandi", "login": "masuk", "logout": "keluar",
    "sign": "daftar", "register": "daftar", "download": "unduh", "upload": "unggah",
    "update": "perbarui", "install": "pasang", "aplikasi": "aplikasi",
    "web": "situs", "link": "tautan", "klik": "tekan", "menu": "menu",
    "user": "pengguna", "error": "kesalahan", "bug": "kutu", "hang": "macet",
    "lag": "lambat", "lemot": "lambat", "rusak": "rusak", "cacat": "cacat",
    "pecah": "pecah", "bocor": "bocor", "patah": "patah", "penyok": "penyok",
    "lecet": "lecet", "kusam": "kusam", "luntur": "luntur", "pudar": "pudar",
    "sobek": "robek", "bolong": "berlubang", "hilang": "hilang", "salah": "salah",
    "kurang": "kurang", "lebih": "lebih", "beda": "beda", "sama": "sama",
    "asli": "asli", "palsu": "palsu", "baru": "baru", "bekas": "bekas",
    "second": "bekas", "reject": "rusak", "refurbished": "rekondisi",
    "garansi": "garansi", "resmi": "resmi", "distributor": "penyalur",
    "toko": "toko", "gudang": "gudang", "pabrik": "pabrik", "kantor": "kantor",
    "rumah": "rumah", "alamat": "alamat", "kota": "kota", "kabupaten": "kabupaten",
    "provinsi": "provinsi", "negara": "negara", "indonesia": "indonesia",
    "jakarta": "jakarta", "bandung": "bandung", "surabaya": "surabaya",
    "medan": "medan", "makassar": "makassar", "semarang": "semarang",
    "jogja": "yogyakarta", "yogya": "yogyakarta", "solo": "surakarta",
    "bali": "bali", "lombok": "lombok", "batam": "batam", "palembang": "palembang",
    "pekanbaru": "pekanbaru", "lampung": "lampung", "padang": "padang",
    "aceh": "aceh", "papua": "papua", "maluku": "maluku", "sulawesi": "sulawesi",
    "kalimantan": "kalimantan", "sumatera": "sumatera", "jawa": "jawa",
}

def clean_text(text):
    """
    Cleans text by removing punctuation, numbers, and converting to lowercase.
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove whitespace
    text = text.strip()
    
    return text

def normalize_slang_word(word):
    return SLANG_DICT.get(word, word)

def get_stopwords():
    """
    Returns a set of common Indonesian stopwords.
    """
    return set([
        'yang', 'di', 'dan', 'itu', 'dengan', 'untuk', 'tidak', 'ini', 'dari', 
        'dalam', 'akan', 'pada', 'juga', 'saya', 'ke', 'karena', 'tersebut', 
        'bisa', 'ada', 'mereka', 'lebih', 'sudah', 'atau', 'saat', 'oleh', 
        'telah', 'menjadi', 'orang', 'ia', 'kita', 'aku', 'kamu', 'dia',
        'sangat', 'sekali', 'banget', 'yg', 'ga', 'gak', 'tak', 'tp', 'kalo',
        'kapan', 'dimana', 'siapa', 'mengapa', 'bagaimana', 'aja', 'sih', 'kok',
        'deh', 'dong', 'tuh', 'kan', 'lah', 'pun', 'mah', 'nah', 'loh'
    ])

def preprocess_text(text):
    """
    Full preprocessing pipeline: cleaning, slang normalization, stopword removal, and stemming.
    """
    text = clean_text(text)
    
    words = text.split()
    
    # Slang Normalization
    normalized_words = [normalize_slang_word(word) for word in words]
    
    stopwords = get_stopwords()
    filtered_words = [word for word in normalized_words if word not in stopwords]
    
    # Stemming (Sastrawi)
    stemmed_words = [stemmer.stem(word) for word in filtered_words]
    
    return " ".join(stemmed_words)
