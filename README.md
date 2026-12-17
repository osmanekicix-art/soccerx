# iddia

Maç sonucu tahmin modeli. Kendi olasılıklarını bahis oranlarından çıkardığı "adil" olasılıklarla karşılaştırır ve
**önce modelin piyasayı yenip yenmediğini** ölçer, bahis önerisini ondan sonra gösterir.

Veri: [football-data.co.uk](https://www.football-data.co.uk) (sonuçlar ve oranlar, Süper Lig `T1` dahil).
Model: Dixon-Coles (takım başına atak/savunma gücü, ev sahibi avantajı, eski maçlar daha az ağırlıklı).

## Veri

`data/` altında Süper Lig'in 2022/23 - 2026/27 sezonları hazır gelir (13 Aralık 2026 itibarıyla; son sezon devam ediyor).
Kaynak: [football-data.co.uk](https://www.football-data.co.uk), kişisel/ticari olmayan kullanım içindir, sitenin koşullarına bak.
Site ağında açılıyorsa `python -m iddia fetch` günceller; açılmıyorsa dosyalar olduğu gibi kullanılır
(devam eden sezonu yenileyemezse uyarı verip eldekini kullanır). `predict` güncel oranlar için siteye bağlanmak zorundadır.

## Kurulum

```
pip install -r requirements-iddia.txt
python -m pytest                       # 12 test, internet gerekmez
```

## Kullanım

```
python -m iddia fetch --leagues T1                    # veriyi indirir (data/ altına, önbelleğe alır)
python -m iddia backtest --league T1                  # modeli kapanış oranlarına karşı sınar
python -m iddia predict --league T1                   # yaklaşan maçları güncel oranlarla fiyatlar
python -m iddia predict --league T1 --home Galatasaray --away Fenerbahce --odds 2.1 3.4 3.5
```

Lig kodları: `T1` Süper Lig, `E0` Premier League, `SP1` La Liga, `D1` Bundesliga, `I1` Serie A, `F1` Ligue 1, ...
Takım adları football-data'daki yazımıyla girilir; bilinmeyen takımda en yakın öneri gösterilir.

## Çıktıyı nasıl okumalı

1. **`backtest` önce.** Her maç, yalnızca ondan önceki maçlarla eğitilmiş modelle tahmin edilir (test bunu doğrular).
   İlk bakılacak satır `log loss  model … market …`. Model piyasadan **düşük** değilse `predict`'in gösterdikleri
   bir dayanak değildir; rapor bunu açıkça yazar.
2. **ROI'nin yanındaki aralığa bak.** 95% aralığı sıfırı içeriyorsa kazanç ile şans ayırt edilemiyor.
3. **Ortalama kapanış oranı farkı (CLV)** pozitifse aldığın oran, piyasanın vardığı yerden iyiydi. ROI'den daha kararlı bir işarettir.
4. `predict` yalnızca beklenen değeri `--min-edge` (varsayılan %5) üstünde olan sonuçları gösterir; `--all` hepsini listeler.
   `stake_pct`, çeyrek Kelly ile hesaplanan ve %5'te sınırlanan kasa yüzdesidir.

## Sınırlar

- Model gol sayılarından yola çıkar. Sakatlık, kadro, motivasyon, hava, son dakika oran hareketini bilmez; bunların hepsi oranda var.
- Yeni çıkan takımlar (geçmişi olmayanlar) atlanır.
- Bahis oranları kapanışta genellikle çok isabetlidir; kamuya açık verilerle piyasayı sürekli yenmek zordur. Bu araç bunu ölçmek içindir, vaat etmek için değil.
- İndirme kodu bu geliştirme ortamında **denenmedi** (football-data.co.uk'e erişim yoktu). Sütun adları (`PSCH`, `B365CH`, `Avg…`) sitenin notlarına göre yazıldı; bir sezonda eksikse sonraki öncelikli bookmaker'a düşülür, hiçbiri yoksa o maç oransız sayılır.
- Bahis kayıp getirebilir. Yalnızca kaybetmeyi göze alabileceğin parayla, ve yasal/lisanslı operatörler üzerinden oyna.
