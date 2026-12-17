import json
import cv2
import numpy as np

from gorev1 import roi_kes, renk_histogrami
from gorev2 import lbp_histogrami, hog_vektoru, diger_oznitelikler


def oklid_uzakligi(a, b):
    """İki nokta arasındaki düz çizgi mesafesi."""
    return np.sqrt(np.sum((a - b) ** 2))


def kosinus_uzakligi(a, b):
    """İki vektör arasındaki açıya bakar (1 - kosinüs benzerliği)."""
    payda = np.linalg.norm(a) * np.linalg.norm(b)
    if payda == 0:  
        return 1.0
    return 1 - np.dot(a, b) / payda


def ki_kare_uzakligi(a, b):
    """Histogramlar için çok kullanılır (değerler negatif olmamalı)."""
    return 0.5 * np.sum((a - b) ** 2 / (a + b + 1e-10))  


def karar_ver(lbp_uzaklik, hog_uzaklik):
    """Basit kural. Eşik değerleri, çıkan uzaklık tablosuna bakılarak seçildi."""
    if lbp_uzaklik > 0.42:      
        return "bos"
    if hog_uzaklik > 0.15:      
        return "egik/ters"
    return "dolu"


OZNITELIKLER = {"Renk": renk_histogrami, "LBP": lbp_histogrami,
                "HoG": hog_vektoru, "Diger": diger_oznitelikler}
OLCUTLER = {"Oklid": oklid_uzakligi, "Kosinus": kosinus_uzakligi,
            "Ki-kare": ki_kare_uzakligi}


if __name__ == "__main__":
    sablon = cv2.imread("sablon_parca.png")
    if sablon is None:
        raise SystemExit("sablon_parca.png bulunamadı. Kodu veri setiyle aynı klasöre koyun.")

    for dosya in ["fikstur_A", "fikstur_B"]:
        resim = cv2.imread(dosya + ".png")
        with open(dosya + "_dogru_cevap.json", encoding="utf-8") as f:
            cevap = json.load(f)

        print("\n" + "=" * 60)
        print(dosya, "- her cebin şablona uzaklığı (Ki-kare / HoG için Kosinüs)")
        print("=" * 60)
        print("satır sütun  durum      Renk    LBP     HoG     Diğer(Öklid)  karar")
        dogru_sayisi = 0

        sablon_vektorleri = {ad: fonk(sablon) for ad, fonk in OZNITELIKLER.items()}

        for cep in cevap["cepler"]:
            x, y = cep["merkez_xy"]
            roi = roi_kes(resim, x, y)

            renk = ki_kare_uzakligi(sablon_vektorleri["Renk"], renk_histogrami(roi))
            lbp = ki_kare_uzakligi(sablon_vektorleri["LBP"], lbp_histogrami(roi))
            h = kosinus_uzakligi(sablon_vektorleri["HoG"], hog_vektoru(roi))
            d = oklid_uzakligi(sablon_vektorleri["Diger"], diger_oznitelikler(roi))

            durum = cep["durum"]
            if "aci_derece" in cep:
                durum += f"({cep['aci_derece']})"  

            karar = karar_ver(lbp, h)
            beklenen = cep["durum"]
            if cep.get("aci_derece", 0) > 30:
                beklenen = "egik/ters"
            if karar == beklenen:
                dogru_sayisi += 1

            print(f"{cep['satir']:^5} {cep['sutun']:^5}  {durum:<10} "
                  f"{renk:.3f}   {lbp:.3f}   {h:.3f}   {d:.3f}         {karar}")

        print(f"Doğru karar: {dogru_sayisi} / {len(cevap['cepler'])}")

    print("\nÖrnek: şablon ile ilk cep (fikstur_A), HoG vektörü")
    a = hog_vektoru(sablon)
    b = hog_vektoru(roi_kes(cv2.imread("fikstur_A.png"), 100, 100))
    for ad, olcut in OLCUTLER.items():
        print(f"  {ad:<8}: {olcut(a, b):.4f}")