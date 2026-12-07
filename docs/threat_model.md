\# Threat Model



\## Korunan varlık

Kullanıcının gizliliği: hangi sitelere/uygulamalara eriştiği ve VPN kullanıp kullanmadığı.



\## Saldırgan

\- Tip: Pasif, on-path gözlemci (ISP, Wi-Fi sahibi, kurum ağı yöneticisi, devlet).

\- Görebildiği: Paket header'ları, paket boyutları, zamanlama, yön, flow süresi; TLS'te SNI.

\- Göremediği: Şifreli payload.

\- Yapabildiği: Etiketli veriyle ML modeli eğitmek.

\- Yapmadığı (kapsam dışı): Trafiği değiştirmek, MITM, cihazı ele geçirmek, şifreyi kırmak.



\## STRIDE

| Kategori | Bu projede | Gerekçe |

|---|---|---|

| Spoofing | Kapsam dışı | Saldırgan pasif |

| Tampering | Kapsam dışı | Saldırgan trafiği değiştirmiyor |

| Repudiation | İlgisiz | — |

| Information Disclosure | ANA TEHDİT | Şifreli trafikten uygulama ve VPN kullanımı çıkarılabiliyor |

| Denial of Service | Dolaylı | Sınıflandırma sonucu trafik engellenebilir (örn. VPN engelleme) |

| Elevation of Privilege | Kapsam dışı | — |



\## Attack surface (Wireshark ile gözlendi)

1\. SNI: TLS Client Hello'da şifresiz (örn. i.ytimg.com, www.bbc.com).

2\. Paket boyutu ve zamanlaması: Application Data şifreli ama Length ve Time görünür.



\## Ölçülen sızıntı (ISCXVPN2016, XGBoost, 10 seed)

\- VPN tespiti: macro-F1 0.931 ± 0.004

\- VPN içinde 7 uygulama sınıfı: 0.880 ± 0.007

\- Not: Kullanılan feature'larda SNI yok. Yani SNI gizlense bile (örn. ECH) sızıntı devam ediyor.



\## Savunmaya dair bulgular (ablation, proxy)

\- Sızıntının çoğu IAT (zamanlama), ikinci olarak rate feature'larından geliyor.

\- Tek bir grubu gizlemek yetmiyor: IAT olmadan bile B görevinde 0.755.

\- Olası savunmalar: ECH (SNI'ı gizler), padding, sabit hızlı trafik şekillendirme.

&#x20; \[Kaynak gerekli: maliyetleri ve etkinlikleri literatürden doğrulanacak]



\## Dual-use

Aynı teknik, savunma tarafında da kullanılıyor: kurum ağlarında şifreli trafikte malware tespiti (örn. Cisco ETA, Anderson \& McGrew 2017).

