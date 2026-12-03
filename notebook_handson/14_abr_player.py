"""
14_abr_player.py — Pemutar video tiruan dengan adaptive bitrate (ABR): kenapa video bisa buffering?
IF25-40305 Sistem Teknologi Multimedia · Modul 14 · ITERA

Cara menjalankan (di laptop sendiri, BUKAN di Colab, karena butuh jendela):
    python 14_abr_player.py                          # video contoh video/wawancara_kedip.mp4, diputar berulang
    python 14_abr_player.py video/pejalan_kaki.mp4   # video lain
    python 14_abr_player.py --webcam                 # sumber webcam, seperti siaran live
    python 14_abr_player.py --simpan hasil.mp4       # tanpa jendela: skenario otomatis 90 detik, hasil ke file

Tombol:  0-5 = sinyal internet (0 putus, 1 satu bar, 2 3G, 3 4G lemah, 4 4G, 5 WiFi)
         j = jitter on/off (sinyal naik-turun acak)    m = ganti otak (KECEPATAN / EMBER / MANUAL)
         [ dan ] = turunkan / naikkan kualitas (mode MANUAL)    r = mulai ulang    q = keluar

Tidak ada internet sungguhan di sini. Semuanya DISIMULASIKAN supaya Anda bisa mengatur "sinyal" dengan tombol:
  1. Video dipotong menjadi SEGMEN 2 detik. Tiap segmen tersedia dalam 4 kualitas (bitrate ladder):
        144p 0,3 Mbps | 240p 0,7 Mbps | 360p 1,5 Mbps | 480p 3,0 Mbps
     Kualitas rendah dibuat dengan memperkecil frame lalu menyimpannya sebagai JPEG yang lebih kasar.
  2. MENGUNDUH: segmen 480p berisi 3,0 Mbps x 2 detik = 6 megabit. Dengan sinyal 4G lemah (1,5 Mbps),
     mengunduhnya butuh 4 detik. Segmen yang sudah selesai diunduh masuk ke EMBER (buffer).
  3. MENONTON mengosongkan ember 1 detik per detik. Ember kosong = BUFFERING (video berhenti).
     Ember penuh (20 detik) = pemutar berhenti mengunduh sebentar.
  4. OTAK ABR memilih kualitas segmen berikutnya, SEBELUM mengunduh:
       - KECEPATAN: ukur kecepatan 3 unduhan terakhir, pakai 80%-nya, pilih kualitas tertinggi yang muat.
       - EMBER    : ember < 4 detik -> 144p; ember > 16 detik -> 480p; di antaranya naik bertahap
                    (ide BBA, Huang dkk., 2014).
       - MANUAL   : Anda yang memilih dengan [ dan ], seperti memaksa "720p" di YouTube.
  5. SKOR QoE (ide Yin dkk., 2015), per segmen: kualitas (Mbps) - ganti kualitas mendadak
     - 3 x detik menunggu. Menunggu dihukum paling berat, karena penonton paling benci buffering.

Coba: pilih WiFi (5), tunggu ember penuh, lalu putus (0). Berapa lama video masih jalan?
Lalu ulangi dengan otak MANUAL di 480p dan sinyal 3G (2). Apa yang terjadi?

Butuh: pip install opencv-python numpy
"""
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

FOLDER = os.path.dirname(os.path.abspath(__file__))

# --- 1. Pengaturan ------------------------------------------------------------
LADDER = [  # (tinggi piksel, bitrate Mbps, kualitas JPEG untuk meniru kompresi)
    (144, 0.3, 30),
    (240, 0.7, 45),
    (360, 1.5, 65),
    (480, 3.0, 90),
]
SEG = 2.0                 # panjang satu segmen (detik video)
MAKS_EMBER = 20.0         # ember penuh (detik video)
CADANGAN, BANTAL = 4.0, 12.0  # otak EMBER: di bawah 4 s -> terendah, di atas 4 + 12 s -> tertinggi
AMAN = 0.8                # otak KECEPATAN: pakai 80% dari kecepatan terukur
SINYAL = {                # tombol -> (Mbps, nama)
    "0": (0.0, "putus"), "1": (0.3, "1 bar"), "2": (0.8, "3G"),
    "3": (1.5, "4G lemah"), "4": (3.0, "4G"), "5": (8.0, "WiFi"),
}
OTAK = ["KECEPATAN", "EMBER", "MANUAL"]
LAYAR_W, LAYAR_H = 640, 360       # ukuran area video
KANVAS_W, KANVAS_H = 960, 570

# Warna (B, G, R)
BIRU, EMAS, HIJAU, MERAH = (110, 58, 30), (23, 160, 212), (107, 158, 46), (46, 16, 200)
ABU, PUTIH, GELAP = (152, 143, 138), (245, 245, 245), (30, 26, 24)


# --- 2. Otak pemutar ------------------------------------------------------------
class Pemutar:
    def __init__(self):
        self.mode = 0
        self.lv_manual = 3
        self.reset()

    def reset(self):
        self.posisi = 0.0            # detik video yang sudah ditonton
        self.n_seg = 0               # jumlah segmen yang sudah selesai diunduh
        self.kualitas = {}           # nomor segmen -> level kualitas
        self.unduh = None            # segmen yang sedang diunduh
        self.kecepatan = deque(maxlen=3)
        self.status = "memuat"       # memuat / main / buffering
        self.t_mulai = 0.0           # lama menunggu sebelum video mulai
        self.t_tunggu = 0.0          # lama buffering di tengah
        self.n_berhenti = 0
        self.n_ganti = 0
        self.jumlah_q = 0.0          # untuk skor QoE
        self.jumlah_ganti = 0.0
        self.lv_terakhir = None

    @property
    def ember(self):                 # video yang sudah diunduh tapi belum ditonton (detik)
        return self.n_seg * SEG - self.posisi

    def pilih(self):
        if OTAK[self.mode] == "MANUAL":
            return self.lv_manual
        if OTAK[self.mode] == "EMBER":
            e = self.ember
            if e <= CADANGAN:
                return 0
            boleh = LADDER[0][1] + (e - CADANGAN) / BANTAL * (LADDER[-1][1] - LADDER[0][1])
            return max(i for i, (_, mbps, _) in enumerate(LADDER) if mbps <= boleh)
        if not self.kecepatan:       # KECEPATAN, belum pernah mengukur: mulai dari terendah
            return 0
        perkiraan = len(self.kecepatan) / sum(1 / k for k in self.kecepatan)   # rata-rata harmonik
        cocok = [i for i, (_, mbps, _) in enumerate(LADDER) if mbps <= AMAN * perkiraan]
        return max(cocok) if cocok else 0

    def langkah(self, dt, mbps):
        # (a) MENGUNDUH: mulai segmen baru kalau ember belum penuh
        if self.unduh is None and self.ember <= MAKS_EMBER - SEG:
            lv = self.pilih()
            total = LADDER[lv][1] * SEG
            self.unduh = {"lv": lv, "sisa": total, "total": total, "lama": 0.0}
        if self.unduh is not None:
            u = self.unduh
            u["sisa"] -= mbps * dt
            u["lama"] += dt
            if u["sisa"] <= 0:                       # segmen selesai -> masuk ember
                self.kualitas[self.n_seg] = u["lv"]
                self.n_seg += 1
                self.kecepatan.append(u["total"] / max(u["lama"], 1e-3))
                q = LADDER[u["lv"]][1]
                self.jumlah_q += q
                if self.lv_terakhir is not None and self.lv_terakhir != u["lv"]:
                    self.n_ganti += 1
                    self.jumlah_ganti += abs(q - LADDER[self.lv_terakhir][1])
                self.lv_terakhir = u["lv"]
                self.unduh = None
        # (b) MENONTON
        if self.status == "main":
            maju = min(dt, self.ember)
            self.posisi += maju
            if self.ember <= 1e-6:                   # ember kosong!
                self.status = "buffering"
                self.n_berhenti += 1
        else:
            if self.status == "memuat":
                self.t_mulai += dt
            else:
                self.t_tunggu += dt
            if self.ember >= SEG:                    # satu segmen siap -> lanjut
                self.status = "main"

    def lv_tampil(self):
        return self.kualitas.get(int(self.posisi // SEG), self.kualitas.get(int(self.posisi // SEG) - 1, 0))

    def skor(self):
        if self.n_seg == 0:
            return 0.0
        hukuman = LADDER[-1][1] * (self.t_mulai + self.t_tunggu)
        return (self.jumlah_q - self.jumlah_ganti - hukuman) / self.n_seg


# --- 3. Sumber video ------------------------------------------------------------
class Sumber:
    def __init__(self, path, webcam):
        self.webcam = webcam
        self.cap = cv2.VideoCapture(0 if webcam else path)
        if not self.cap.isOpened():
            sys.exit(f"Tidak bisa membuka {'webcam' if webcam else path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not webcam else 0
        self.idx = -1
        self.frame = None

    def ambil(self, posisi, jalan):
        if self.webcam:                           # siaran live: frame terbaru, beku saat buffering
            ok, fr = self.cap.read()
            if ok and (jalan or self.frame is None):
                self.frame = cv2.flip(fr, 1)
            return self.frame
        target = int(posisi * self.fps) % max(self.n, 1)
        if target < self.idx:                     # video habis -> putar ulang dari awal
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.idx = -1
        while self.idx < target:
            ok, fr = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.idx = -1
                continue
            self.idx += 1
            self.frame = fr
        return self.frame


def pas_layar(fr):
    # perbesar/perkecil supaya pas 640x360 tanpa merusak perbandingan sisi
    h, w = fr.shape[:2]
    s = min(LAYAR_W / w, LAYAR_H / h)
    kecil = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = np.zeros((LAYAR_H, LAYAR_W, 3), np.uint8)
    y, x = (LAYAR_H - kecil.shape[0]) // 2, (LAYAR_W - kecil.shape[1]) // 2
    out[y:y + kecil.shape[0], x:x + kecil.shape[1]] = kecil
    return out


def turunkan_kualitas(fr, lv):
    # tiru segmen kualitas rendah: perkecil ke 144/240/360/480p, kompres JPEG, lalu perbesar lagi
    tinggi, _, q = LADDER[lv]
    h, w = fr.shape[:2]
    kecil = cv2.resize(fr, (max(2, int(w * tinggi / h)), tinggi), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", kecil, [cv2.IMWRITE_JPEG_QUALITY, q])
    kecil = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.resize(kecil, (w, h), interpolation=cv2.INTER_LINEAR)


# --- 4. Tampilan ------------------------------------------------------------------
def teks(img, s, xy, skala=0.5, warna=PUTIH, tebal=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, skala, warna, tebal, cv2.LINE_AA)


def gambar(kanvas, video, p, mbps, nama_sinyal, jitter, riwayat, t_jam):
    kanvas[:] = GELAP
    lv = p.lv_tampil()
    v = turunkan_kualitas(video, lv)
    if p.status != "main":                         # layar redup + lingkaran berputar
        v = (v * 0.35).astype(np.uint8)
        sudut = int(t_jam * 360) % 360
        cv2.ellipse(v, (LAYAR_W // 2, LAYAR_H // 2 - 10), (28, 28), 0, sudut, sudut + 270, PUTIH, 4, cv2.LINE_AA)
        teks(v, "Memuat..." if p.status == "memuat" else "Buffering...", (LAYAR_W // 2 - 70, LAYAR_H // 2 + 50), 0.8)
    kanvas[:LAYAR_H, :LAYAR_W] = v
    cv2.rectangle(kanvas, (8, 8), (110, 36), (0, 0, 0), -1)
    teks(kanvas, f"{LADDER[lv][0]}p", (16, 30), 0.7, EMAS, 2)

    # Panel kanan
    x0 = LAYAR_W + 16
    teks(kanvas, "SINYAL", (x0, 26), 0.45, ABU)
    teks(kanvas, f"{nama_sinyal}  {mbps:.1f} Mbps" + ("  ~jitter" if jitter else ""), (x0, 50), 0.6, PUTIH, 2)
    teks(kanvas, "OTAK ABR", (x0, 80), 0.45, ABU)
    teks(kanvas, OTAK[p.mode], (x0, 104), 0.6, EMAS, 2)

    teks(kanvas, "KUALITAS  (diputar / diunduh)", (x0, 134), 0.45, ABU)
    for i in range(len(LADDER) - 1, -1, -1):
        y = 146 + (len(LADDER) - 1 - i) * 26
        warna = BIRU if i == lv else (60, 56, 54)
        cv2.rectangle(kanvas, (x0, y), (x0 + 200, y + 20), warna, -1)
        if p.unduh is not None and p.unduh["lv"] == i:   # batang kemajuan unduhan
            frac = 1 - p.unduh["sisa"] / p.unduh["total"]
            cv2.rectangle(kanvas, (x0, y + 16), (x0 + int(200 * frac), y + 20), EMAS, -1)
            cv2.rectangle(kanvas, (x0, y), (x0 + 200, y + 20), EMAS, 1)
        teks(kanvas, f"{LADDER[i][0]}p", (x0 + 8, y + 15), 0.45)
        teks(kanvas, f"{LADDER[i][1]:.1f} Mbps", (x0 + 110, y + 15), 0.45)
        if p.mode == 2 and i == p.lv_manual:
            teks(kanvas, "<", (x0 + 210, y + 15), 0.5, EMAS, 2)

    y = 270
    teks(kanvas, f"EMBER (buffer) {p.ember:4.1f} / {MAKS_EMBER:.0f} detik", (x0, y), 0.45, ABU)
    cv2.rectangle(kanvas, (x0, y + 8), (x0 + 260, y + 30), (60, 56, 54), -1)
    lebar = int(260 * min(p.ember / MAKS_EMBER, 1))
    cv2.rectangle(kanvas, (x0, y + 8), (x0 + lebar, y + 30), MERAH if p.ember < CADANGAN else HIJAU, -1)
    if p.mode == 1:
        for batas in (CADANGAN, CADANGAN + BANTAL):
            xb = x0 + int(260 * batas / MAKS_EMBER)
            cv2.line(kanvas, (xb, y + 4), (xb, y + 34), PUTIH, 1)

    y = 330
    teks(kanvas, f"mulai: {p.t_mulai:.1f} s", (x0, y), 0.5)
    teks(kanvas, f"buffering: {p.n_berhenti}x  ({p.t_tunggu:.1f} s)", (x0, y + 22), 0.5,
         MERAH if p.n_berhenti else PUTIH)
    teks(kanvas, f"ganti kualitas: {p.n_ganti}x", (x0, y + 44), 0.5)
    teks(kanvas, f"skor QoE: {p.skor():.2f}", (x0, y + 70), 0.65, EMAS, 2)

    # Grafik 60 detik terakhir di bawah
    gy0, gy1, gx0, gx1 = LAYAR_H + 30, KANVAS_H - 34, 50, KANVAS_W - 20
    teks(kanvas, "60 detik terakhir:", (10, LAYAR_H + 20), 0.45, ABU)
    teks(kanvas, "bandwidth", (170, LAYAR_H + 20), 0.45, ABU)
    teks(kanvas, "kualitas diputar", (270, LAYAR_H + 20), 0.45, (230, 150, 90))
    teks(kanvas, "ember", (420, LAYAR_H + 20), 0.45, HIJAU)
    maks_mbps = 8.5

    def gy(nilai, maks):
        return int(gy1 - (gy1 - gy0) * min(nilai, maks) / maks)

    for _, mbps_l, _ in LADDER:
        cv2.line(kanvas, (gx0, gy(mbps_l, maks_mbps)), (gx1, gy(mbps_l, maks_mbps)), (55, 52, 50), 1)
    for nilai in (0, 3, 8):
        teks(kanvas, f"{nilai}", (gx0 - 22, gy(nilai, maks_mbps) + 5), 0.4, ABU)
    teks(kanvas, "Mbps", (4, gy0 + 4), 0.35, ABU)
    if len(riwayat) > 1:
        t_akhir = riwayat[-1][0]
        def gx(t):
            return int(gx1 - (gx1 - gx0) * (t_akhir - t) / 60)
        for (ta, ba, qa, ea), (tb, bb, qb, eb) in zip(list(riwayat)[:-1], list(riwayat)[1:]):
            cv2.line(kanvas, (gx(ta), gy(ba, maks_mbps)), (gx(tb), gy(bb, maks_mbps)), ABU, 1, cv2.LINE_AA)
            cv2.line(kanvas, (gx(ta), gy(ea, MAKS_EMBER)), (gx(tb), gy(eb, MAKS_EMBER)), HIJAU, 1, cv2.LINE_AA)
            cv2.line(kanvas, (gx(ta), gy(qa, maks_mbps)), (gx(tb), gy(qa, maks_mbps)), (230, 150, 90), 2)
            cv2.line(kanvas, (gx(tb), gy(qa, maks_mbps)), (gx(tb), gy(qb, maks_mbps)), (230, 150, 90), 2)
    teks(kanvas, "0-5 sinyal  j jitter  m otak  [ ] kualitas  r ulang  q keluar", (10, KANVAS_H - 10), 0.45, ABU)


# --- 5. Program utama ------------------------------------------------------------
def main():
    argumen = [a for a in sys.argv[1:] if not a.startswith("--")]
    simpan = sys.argv[sys.argv.index("--simpan") + 1] if "--simpan" in sys.argv else None
    if simpan in argumen:
        argumen.remove(simpan)
    webcam = "--webcam" in sys.argv
    path = argumen[0] if argumen else os.path.join(FOLDER, "video", "wawancara_kedip.mp4")
    sumber = Sumber(path, webcam)

    p = Pemutar()
    kunci_sinyal = "4"
    jitter = False
    faktor_jitter, t_jitter = 1.0, 0.0
    riwayat = deque()
    t_catat = 0.0
    kanvas = np.zeros((KANVAS_H, KANVAS_W, 3), np.uint8)
    rng = np.random.default_rng()

    # Skenario otomatis untuk --simpan (tanpa jendela): (mulai detik, tombol sinyal, jitter)
    skenario = [(0, "5", False), (15, "2", False), (35, "0", False), (43, "4", False),
                (60, "3", True), (75, "5", False)]
    if simpan:
        p.mode = 1
        rng = np.random.default_rng(0)
        penulis = cv2.VideoWriter(simpan, cv2.VideoWriter_fourcc(*"mp4v"), 30, (KANVAS_W, KANVAS_H))
        dt_tetap, durasi = 1 / 30, 90.0
        print(f"Merekam skenario otomatis {durasi:.0f} detik (otak EMBER) ke {simpan} ...")

    t_sim = 0.0
    t_lalu = time.perf_counter()
    while True:
        if simpan:
            dt = dt_tetap
            for t0, k, j in skenario:
                if t_sim >= t0:
                    kunci_sinyal, jitter = k, j
        else:
            sekarang = time.perf_counter()
            dt = min(sekarang - t_lalu, 0.1)        # jaga-jaga kalau jendela sempat macet
            t_lalu = sekarang
        t_sim += dt

        if jitter and t_sim - t_jitter > 0.5:        # sinyal berubah acak tiap 0,5 detik
            faktor_jitter, t_jitter = rng.uniform(0.3, 1.5), t_sim
        mbps = SINYAL[kunci_sinyal][0] * (faktor_jitter if jitter else 1.0)

        p.langkah(dt, mbps)
        if t_sim - t_catat >= 0.25:
            riwayat.append((t_sim, mbps, LADDER[p.lv_tampil()][1], p.ember))
            t_catat = t_sim
            while riwayat and t_sim - riwayat[0][0] > 60:
                riwayat.popleft()

        video = sumber.ambil(p.posisi, p.status == "main")
        if video is None:
            continue
        gambar(kanvas, pas_layar(video), p, mbps, SINYAL[kunci_sinyal][1], jitter, riwayat, t_sim)

        if simpan:
            penulis.write(kanvas)
            if t_sim >= durasi:
                break
            continue
        cv2.imshow("Modul 14 - Pemutar ABR", kanvas)
        tombol = cv2.waitKey(1) & 0xFF
        if tombol == ord("q"):
            break
        if chr(tombol) in SINYAL:
            kunci_sinyal = chr(tombol)
        elif tombol == ord("j"):
            jitter = not jitter
        elif tombol == ord("m"):
            p.mode = (p.mode + 1) % len(OTAK)
        elif tombol == ord("["):
            p.lv_manual = max(0, p.lv_manual - 1)
        elif tombol == ord("]"):
            p.lv_manual = min(len(LADDER) - 1, p.lv_manual + 1)
        elif tombol == ord("r"):
            p.reset()
            riwayat.clear()

    print(f"mulai {p.t_mulai:.1f} s | buffering {p.n_berhenti}x ({p.t_tunggu:.1f} s) | "
          f"ganti kualitas {p.n_ganti}x | skor QoE {p.skor():.2f}")
    if simpan:
        penulis.release()
        print("tersimpan:", simpan)
    else:
        cv2.destroyAllWindows()
    sumber.cap.release()


if __name__ == "__main__":
    main()
