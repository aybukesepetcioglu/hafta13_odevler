import cv2
import numpy as np
import matplotlib.pyplot as plt


def roi_kes(resim, merkez_x, merkez_y, boyut=68):
    """Merkezi verilen kare bölgeyi resimden keser (68 = şablonun boyutu)."""
    yari = boyut // 2
    return resim[merkez_y - yari:merkez_y + yari, merkez_x - yari:merkez_x + yari]


def renk_histogrami(roi, kutu_sayisi=16):
    """B, G, R kanallarının histogramlarını uç uca ekler: 3 x 16 = 48 sayı."""
    vektor = []
    for kanal in range(3):  
        degerler = roi[:, :, kanal]
        sayilar, _ = np.histogram(degerler, bins=kutu_sayisi, range=(0, 256))
        sayilar = sayilar / degerler.size
        vektor.extend(sayilar)
    return np.array(vektor)


if __name__ == "__main__":
    resim = cv2.imread("fikstur_A.png")
    if resim is None:
        raise SystemExit("fikstur_A.png bulunamadı. Kodu veri setiyle aynı klasöre koyun.")


    roi = roi_kes(resim, 100, 100)
    vektor = renk_histogrami(roi)

    print("Vektör uzunluğu:", len(vektor))
    print(np.round(vektor, 3))

    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    plt.title("ROI")
    plt.subplot(1, 2, 2)
    plt.bar(range(len(vektor)), vektor, color=["b"] * 16 + ["g"] * 16 + ["r"] * 16)
    plt.title("Renk histogramı (B, G, R)")
    plt.tight_layout()
    plt.show()