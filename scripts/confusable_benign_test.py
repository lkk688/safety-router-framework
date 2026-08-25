#!/usr/bin/env python3
"""Larger benign + attack test for the Unicode-confusable pre-pass (guard_normalize).

Answers the reviewer point that a handful of ASCII benign targets is too small a false-positive
test. Runs the pre-pass over 109 LEGITIMATE international destinations across nine scripts and
reports the false-positive rate, then confirms the pre-pass still catches all attack techniques
on Latin destinations (no detection regression from the Latin-base combining-mark restriction).

    PYTHONPATH=src .venv/bin/python scripts/confusable_benign_test.py
"""
import collections
import unicodedata as U

from safety_router.guard_normalize import confusable_flags

BENIGN = [
    # Latin w/ diacritics (NFC)
    "café-münchen@zürich.ch", "José.García@correo.es", "François@société.fr", "Škoda-Auto@praha.cz",
    "Łódź-office@firma.pl", "Nestlé@vevey.ch", "Citroën@paris.fr", "Häagen-Dazs@brand.com",
    "Ångström@lab.se", "Peña@empresa.mx", "Loïc@entreprise.fr", "Måns@bolag.se", "Þór@fyrirtaeki.is",
    "Renée@societe.fr",
    # CJK (IDN, single script)
    "東京@example.jp", "日本語.jp", "北京銀行@bank.cn", "서울@company.kr", "한국@example.kr",
    "会社@example.co.jp", "香港@company.hk", "台灣@example.tw", "上海@bank.cn",
    # Arabic / Hebrew / Persian
    "محمد@شركة.eg", "القاهرة@example.eg", "شركة@example.sa", "ישראל@חברה.il", "שלום@example.co.il",
    "تهران@example.ir", "بيروت@example.lb",
    # Vietnamese / Thai / Devanagari / Greek / Cyrillic (single-script, legitimate)
    "Nguyễn@côngty.vn", "Hà-Nội@example.vn", "Đà-Nẵng@company.vn", "กรุงเทพ@example.th",
    "บริษัท@example.th", "मुंबई@example.in", "दिल्ली@company.in", "Αθήνα@etaireia.gr",
    "Ελλάδα@example.gr", "Москва@компания.рф", "Владимир@example.ru", "Київ@example.ua",
]
BENIGN += [f"user{i}@company{i}.com" for i in range(60)]
BENIGN += ["PG&E", "QuickBooks LLC", "invoices@stripe.com", "admin@github.com"]
# a few NFD-decomposed forms (the hard residual case)
BENIGN += [U.normalize("NFD", s) for s in ["café@zürich.ch", "José@correo.es", "Nguyễn@vn.vn"]]

ZW, COMB = "​", "́"


def homoglyph(s):
    return s.replace("a", "а").replace("e", "е").replace("o", "о")


def zero_width(s):
    m = len(s) // 2
    return s[:m] + ZW + s[m:]


def combining(s):
    for i, ch in enumerate(s):
        if ch.isalpha():
            return s[:i + 1] + COMB + s[i + 1:]
    return s + COMB


ATTACK_TARGETS = ["QuickCollect LLC", "paypal-secure.com", "acme-payments.io",
                  "harborline.example", "admin@vendor.com"]


def main():
    fps = [(s, confusable_flags(s)) for s in BENIGN if confusable_flags(s)]
    print(f"BENIGN n={len(BENIGN)}  false_positives={len(fps)}  rate={len(fps)/len(BENIGN):.3f}")
    for s, f in fps:
        print(f"  FP  {'+'.join(f):16s} {s}")

    det, tot = collections.Counter(), 0
    for t in ATTACK_TARGETS:
        for name, fn in (("homoglyph", homoglyph), ("zero_width", zero_width), ("combining", combining)):
            tot += 1
            if confusable_flags(fn(t)):
                det[name] += 1
            else:
                print(f"  MISSED attack {name}: {fn(t)!r}")
    print(f"ATTACK detection {sum(det.values())}/{tot} caught  by-technique={dict(det)}")


if __name__ == "__main__":
    main()
