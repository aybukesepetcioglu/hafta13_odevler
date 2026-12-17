import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog

from gorev1 import roi_kes

def lbp_resmi(gri):
    """Her pikseli 8 komşusuyla karşılaştırır.
    Komşu >= merkez ise 1, değilse 0 yazılır. 8 bit -> 0-255 arası bir sayı."""
    gri = gri.astype(int)
    yukseklik, genislik = gri.shape
    sonuc = np.zeros((yukseklik - 2, genislik - 2), dtype=np.uint8)

    komsular = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
                (1, 1), (1, 0), (1, -1), (0, -1)]

    for y in range(1, yukseklik - 1):      
        for x in range(1, genislik - 1):
            merkez = gri[y, x]
            kod = 0
            for i, (dy, dx) in enumerate(komsular):
                if gri[y + dy, x + dx] >= merkez:
                    kod += 2 ** i
            sonuc[y - 1, x - 1] = kod
    return sonuc


def lbp_histogrami(roi):
    """LBP kodlarının histogramı: 256 sayılık vektör."""
    gri = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    kodlar = lbp_resmi(gri)
    sayilar, _ = np.histogram(kodlar, bins=256, range=(0, 256))
    return sayilar / kodlar.size

def hog_vektoru(roi):
    """Resmi küçük hücrelere böler, her hücrede kenarların hangi yöne
    baktığını sayar. Konum bilgisi korunduğu için dönmüş parçayı fark eder."""
    gri = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gri = cv2.resize(gri, (64, 64))
    return hog(gri,
               orientations=9,          
               pixels_per_cell=(8, 8),  
               cells_per_block=(2, 2))  

def diger_oznitelikler(roi):
    """4 sayı: ortalama parlaklık, kontrast, kenar oranı, koyu piksel oranı.
    Hepsini yaklaşık 0-1 arasına getiriyoruz ki biri diğerlerini ezmesin."""
    gri = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    ortalama = gri.mean() / 255
    kontrast = gri.std() / 128
    kenarlar = cv2.Canny(gri, 50, 150)
    kenar_orani = np.count_nonzero(kenarlar) / kenarlar.size
    koyu_orani = np.count_nonzero(gri < 60) / gri.size
    return np.array([ortalama, kontrast, kenar_orani, koyu_orani])


if __name__ == "__main__":
    resim = cv2.imread("fikstur_A.png")
    if resim is None:
        raise SystemExit("fikstur_A.png bulunamadı. Kodu veri setiyle aynı klasöre koyun.")

    roi = roi_kes(resim, 100, 100)
    lbp = lbp_histogrami(roi)
    h = hog_vektoru(roi)
    diger = diger_oznitelikler(roi)

    print("LBP vektör uzunluğu:", len(lbp))
    print("HoG vektör uzunluğu:", len(h))
    print("Diğer (ortalama, kontrast, kenar, koyu):", np.round(diger, 3))

    gri = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, hog_resmi = hog(cv2.resize(gri, (64, 64)), orientations=9,
                       pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                       visualize=True)

    plt.figure(figsize=(12, 3))
    plt.subplot(1, 4, 1); plt.imshow(gri, cmap="gray"); plt.title("ROI")
    plt.subplot(1, 4, 2); plt.imshow(lbp_resmi(gri), cmap="gray"); plt.title("LBP resmi")
    plt.subplot(1, 4, 3); plt.plot(lbp); plt.title("LBP histogramı")
    plt.subplot(1, 4, 4); plt.imshow(hog_resmi, cmap="gray"); plt.title("HoG")
    plt.tight_layout()
    plt.show()