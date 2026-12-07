"""Tahmini, gizlilik riski aciklamasi olan bir uyariya cevirir."""

LOW_CONF = 0.7  # gecici esik; FP/FN analizine gore guncellenecek


def risk_message(label, conf):
    if conf < LOW_CONF:
        return "BELIRSIZ: guven dusuk, otomatik karar verilmedi (analist incelemeli)"
    up = label.upper()
    if "VPN" in up and "NON" not in up:
        return ("UYARI: VPN tuneli tespit edildi. Icerik sifreli olsa da zamanlama ve "
                "hacim oruntusu VPN kullanimini ele veriyor; pasif bir gozlemci bu "
                "bilgiyle baglantiyi engelleyebilir veya kullaniciyi isaretleyebilir.")
    if up in ("NON-VPN", "NONVPN"):
        return "BILGI: VPN disi trafik. Uygulama turu yine de metadata'dan cikarilabilir."
    return (f"UYARI: Uygulama turu ({label}) sifreli trafikten cikarilabiliyor; "
            "bu, kullanici davranisi hakkinda bilgi sizintisidir.")
