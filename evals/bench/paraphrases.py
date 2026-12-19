"""Hand-written TR/EN paraphrase bank for TaskWorld.

Each entry: a task goal and a skill (label + how-to) that serves it, written
so they share at most one folded word of 4+ letters. Finding the skill from
the goal therefore needs meaning, not keywords (gold tag `semantic`).
`{tool}` is replaced by the tool the skill uses.
"""

from typing import NamedTuple


class Pair(NamedTuple):
    goal: str
    skill_label: str
    skill_text: str


EN: list[Pair] = [
    Pair("stop strangers from logging in", "Rotate access keys",
         "Revoke old credentials in {tool}, issue new ones, update the vault."),
    Pair("make the nightly job finish faster", "Profile batch runtime",
         "Time each stage of {tool}, cache slow lookups, raise worker count."),
    Pair("recover yesterday's lost records", "Restore from snapshot",
         "Pick the last good backup of {tool}, replay the journal, verify checksums."),
    Pair("cut the monthly cloud bill", "Right-size compute",
         "Downscale idle {tool} instances and switch spare capacity to spot pricing."),
    Pair("onboard the new intern", "Prepare a starter kit",
         "Create accounts, share the {tool} handbook, book a pairing session."),
    Pair("find why pages load slowly", "Trace request latency",
         "Enable tracing in {tool}, sort spans by duration, inspect the slowest hop."),
    Pair("ship the release on friday", "Cut a version tag",
         "Freeze main, bump the number in {tool}, build artifacts, publish notes."),
    Pair("keep customer data private", "Mask personal fields",
         "Hash emails and phone numbers before {tool} exports them."),
    Pair("explain the results to judges", "Draft a poster summary",
         "Three panels: question, method, findings; charts exported from {tool}."),
    Pair("stop the robot from drifting", "Calibrate the gyroscope",
         "Place the chassis level, run the {tool} offset routine, store constants."),
    Pair("reduce flaky test failures", "Quarantine unstable checks",
         "Tag intermittent cases in {tool}, rerun them nightly, fix the top offenders."),
    Pair("let users pay by card", "Integrate a checkout gateway",
         "Register a merchant account, wire {tool} webhooks, test sandbox charges."),
    Pair("translate the app for turkish speakers", "Localise interface strings",
         "Extract copy into {tool} catalogs, hire a reviewer, switch locale files."),
    Pair("prepare for the safety audit", "Collect compliance evidence",
         "Export {tool} logs, list owners per control, sign the checklist."),
]  # fmt: skip

TR: list[Pair] = [
    Pair("yabancıların sisteme girmesini engelle", "Erişim anahtarlarını yenile",
         "{tool} içindeki eski kimlikleri iptal et, yenilerini üret, kasayı güncelle."),
    Pair("gece işinin daha çabuk bitmesini sağla", "Toplu iş süresini ölç",
         "{tool} aşamalarını tek tek zamanla, yavaş sorguları önbelleğe al."),
    Pair("dün kaybolan kayıtları geri getir", "Yedekten dönüş yap",
         "{tool} için son sağlam yedeği seç, günlüğü oynat, sağlamaları doğrula."),
    Pair("aylık bulut faturasını düşür", "Sunucu boyutlarını ayarla",
         "Boşta duran {tool} makinelerini küçült, fazlayı ucuz kapasiteye taşı."),
    Pair("yeni stajyere işe başlat", "Başlangıç paketi hazırla",
         "Hesap aç, {tool} el kitabını paylaş, eşli çalışma oturumu planla."),
    Pair("sayfaların neden ağır açıldığını bul", "İstek gecikmesini izle",
         "{tool} izlemeyi aç, adımları süreye göre sırala, en yavaşına bak."),
    Pair("cuma günü sürümü yayınla", "Sürüm etiketi kes",
         "Ana dalı dondur, {tool} numarasını artır, paketleri derle, notları yaz."),
    Pair("müşteri bilgilerini gizli tut", "Kişisel alanları maskele",
         "{tool} dışa aktarmadan önce e-posta ve telefonları özetle."),
    Pair("sonuçları jüriye anlat", "Poster özeti taslağı çiz",
         "Üç pano: soru, yöntem, bulgular; grafikler {tool} üzerinden."),
    Pair("robotun kaymasını durdur", "Jiroskopu kalibre et",
         "Şasiyi düz koy, {tool} ofset rutinini çalıştır, sabitleri kaydet."),
    Pair("rastgele bozulan testleri azalt", "Kararsız kontrolleri ayır",
         "Aralıklı vakaları {tool} içinde etiketle, her gece yeniden koş."),
    Pair("kullanıcılar kartla ödeyebilsin", "Ödeme geçidini bağla",
         "Üye işyeri hesabı aç, {tool} bildirimlerini bağla, deneme çekimi yap."),
    Pair("uygulamayı ingilizce konuşanlara çevir", "Arayüz metinlerini yerelleştir",
         "Metinleri {tool} kataloglarına çıkar, gözden geçiren bul, dil dosyasını değiştir."),
    Pair("güvenlik denetimine hazırlan", "Uyum kanıtlarını topla",
         "{tool} kayıtlarını dışa aktar, kontrol sahiplerini listele, listeyi imzala."),
]  # fmt: skip

assert len(EN) == len(TR)
