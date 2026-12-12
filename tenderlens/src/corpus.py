"""Generates a SYNTHETIC bilingual (RO/EN) public-procurement corpus plus a question set with gold labels.

All authorities, projects and figures are invented. The corpus exists so the retrieval pipeline can be
measured reproducibly; it is NOT real tender data and results on it must not be read as real-world accuracy.
"""
import json
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

AUTHORITIES = [
    ("Primăria Comunei Dealu Mare", "Dealu Mare Commune Hall"), ("Consiliul Județean Valea Albă", "Valea Alba County Council"),
    ("Spitalul Municipal Luncavița", "Luncavita Municipal Hospital"), ("Universitatea Tehnică Carpatina", "Carpatina Technical University"),
    ("Compania de Apă Râul Mic", "Raul Mic Water Company"), ("Primăria Orașului Pădurea Nouă", "Padurea Noua Town Hall"),
    ("Direcția de Transport Public Argeșel", "Argesel Public Transport Directorate"), ("Liceul Teoretic Mihai Viteazul Nord", "Mihai Viteazul North High School"),
    ("Agenția Regională de Mediu Sud-Est", "South-East Regional Environment Agency"), ("Muzeul Județean de Istorie Vărșeni", "Varseni County History Museum"),
    ("Administrația Domeniului Public Brădet", "Bradet Public Property Administration"), ("Centrul Cultural Orașul de Sus", "Upper Town Cultural Centre"),
]
OBJECTS = [
    ("Reabilitarea drumului comunal DC12", "Rehabilitation of communal road DC12", "45233142-6"),
    ("Furnizare echipamente IT și licențe software", "Supply of IT equipment and software licences", "30213100-6"),
    ("Servicii de curățenie și întreținere spații", "Cleaning and facility maintenance services", "90911200-8"),
    ("Modernizarea sistemului de iluminat public", "Modernisation of the public lighting system", "34928500-3"),
    ("Achiziția a 4 autobuze electrice", "Purchase of 4 electric buses", "34144910-0"),
    ("Servicii de proiectare și execuție pentru o creșă", "Design and build services for a nursery", "45214100-1"),
    ("Furnizare de medicamente și consumabile medicale", "Supply of medicines and medical consumables", "33690000-3"),
    ("Dezvoltarea unei platforme web de servicii publice", "Development of a public services web platform", "72212000-4"),
    ("Lucrări de reparații la acoperișul clădirii principale", "Roof repair works for the main building", "45261900-3"),
    ("Servicii de pază și monitorizare video", "Security guarding and video monitoring services", "79713000-5"),
]
CRITERIA = [
    ("prețul cel mai scăzut", "lowest price"),
    ("cel mai bun raport calitate-preț", "best price-quality ratio"),
]
QTYPES = ["value", "deadline", "turnover", "experience", "guarantee", "duration", "criterion"]


def fmt_ro(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def build(n_docs: int = 60, seed: int = 7):
    rnd = random.Random(seed)
    combos = [(a, o) for a in AUTHORITIES for o in OBJECTS]
    rnd.shuffle(combos)
    docs, qa = [], []
    for i, (auth, obj) in enumerate(combos[:n_docs]):
        value = rnd.randrange(80, 9000) * 1000
        day, month, year = rnd.randint(1, 28), rnd.randint(1, 12), 2027
        turnover = value * rnd.choice([1, 2])
        years = rnd.choice([3, 5])
        guarantee = rnd.choice([1, 2, 3, 5])
        months = rnd.choice([3, 6, 12, 18, 24, 36])
        crit = rnd.choice(CRITERIA)
        ref = f"TND-{2027000 + i}"
        dl_ro, dl_en = f"{day:02d}.{month:02d}.{year}", f"{year}-{month:02d}-{day:02d}"
        facts = {  # one fact per sentence so an extractive answerer can pick a single sentence
            "value": (f"Valoarea estimată a contractului este {fmt_ro(value)} RON fără TVA.",
                      f"The estimated contract value is RON {value:,} excluding VAT.", [fmt_ro(value), f"{value:,}"]),
            "deadline": (f"Termenul limită pentru depunerea ofertelor este {dl_ro}.",
                         f"The deadline for submitting tenders is {dl_en}.", [dl_ro, dl_en]),
            "turnover": (f"Ofertantul trebuie să aibă o cifră de afaceri medie anuală de cel puțin {fmt_ro(turnover)} RON.",
                         f"The tenderer must have an average annual turnover of at least RON {turnover:,}.", [fmt_ro(turnover), f"{turnover:,}"]),
            "experience": (f"Ofertantul trebuie să fi finalizat contracte similare în ultimii {years} ani.",
                           f"The tenderer must have completed similar contracts in the last {years} years.", [f"{years} ani", f"{years} years"]),
            "guarantee": (f"Garanția de bună execuție este de {guarantee}% din valoarea contractului.",
                          f"The performance guarantee is {guarantee}% of the contract value.", [f"{guarantee}%"]),
            "duration": (f"Durata contractului este de {months} luni.", f"The contract duration is {months} months.",
                         [f"{months} luni", f"{months} months"]),
            "criterion": (f"Criteriul de atribuire este {crit[0]}.", f"The award criterion is {crit[1]}.", [crit[0], crit[1]]),
        }
        general_ro = f"Autoritatea contractantă {auth[0]} organizează procedura {ref} având ca obiect: {obj[0]} (cod CPV {obj[2]}). " + facts["value"][0]
        general_en = f"The contracting authority {auth[1]} is running procedure {ref} for: {obj[1]} (CPV code {obj[2]}). " + facts["value"][1]
        for lang_idx, (lang, general, title) in enumerate((("ro", general_ro, obj[0]), ("en", general_en, obj[1]))):
            if lang == "en" and i >= n_docs // 2:
                continue  # second half of the tenders exist only in Romanian (cross-lingual test)
            k = 0 if lang == "ro" else 1
            filler = ("Ofertele se depun exclusiv electronic prin platforma națională de achiziții publice. Clarificările se solicită cu cel puțin 6 zile înainte de termen."
                      if lang == "ro" else
                      "Tenders are submitted exclusively through the national e-procurement platform. Clarifications must be requested at least 6 days before the deadline.")
            chunks = {
                "general": general,
                "deadline": facts["deadline"][k] + " " + filler,
                "eligibility": facts["turnover"][k] + " " + facts["experience"][k],
                "award": facts["criterion"][k],
                "contract": facts["guarantee"][k] + " " + facts["duration"][k],
            }
            docs.append({"doc_id": i, "lang": lang, "title": f"{title} ({auth[k]})", "ref": ref, "chunks": chunks})
        chunk_of = {"value": "general", "deadline": "deadline", "turnover": "eligibility", "experience": "eligibility",
                    "guarantee": "contract", "duration": "contract", "criterion": "award"}
        q_ro = {"value": "Care este valoarea estimată a contractului pentru {t}?", "deadline": "Până când se pot depune ofertele pentru {t}?",
                "turnover": "Ce cifră de afaceri se cere pentru {t}?", "experience": "Ce experiență similară trebuie să aibă ofertantul la {t}?",
                "guarantee": "Cât este garanția de bună execuție la {t}?", "duration": "Cât durează contractul pentru {t}?",
                "criterion": "Cum se atribuie contractul pentru {t}?"}
        q_en = {"value": "What is the estimated value of the contract for {t}?", "deadline": "By what date must offers be submitted for {t}?",
                "turnover": "What annual turnover is required for {t}?", "experience": "What past experience must bidders show for {t}?",
                "guarantee": "How large is the performance guarantee for {t}?", "duration": "How long does the contract for {t} last?",
                "criterion": "How is the contract awarded for {t}?"}
        for q in QTYPES:
            surface = facts[q][2]
            if i < n_docs // 2:
                qa.append({"question": q_ro[q].format(t=f"{obj[0]} ({auth[0]})"), "doc_id": i, "chunk": chunk_of[q], "type": q,
                           "setting": "ro_to_ro", "gold": surface})
                qa.append({"question": q_en[q].format(t=f"{obj[1]} ({auth[1]})"), "doc_id": i, "chunk": chunk_of[q], "type": q,
                           "setting": "en_to_en", "gold": surface})
            else:  # English question, Romanian-only document
                qa.append({"question": q_en[q].format(t=f"{obj[1]} ({auth[1]})"), "doc_id": i, "chunk": chunk_of[q], "type": q,
                           "setting": "en_to_ro_crosslingual", "gold": surface})
    return docs, qa


def write(n_docs: int = 60, seed: int = 7):
    DATA.mkdir(exist_ok=True)
    docs, qa = build(n_docs, seed)
    (DATA / "docs.json").write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA / "qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=1), encoding="utf-8")
    return docs, qa


def load():
    if not (DATA / "docs.json").exists():
        write()
    return (json.loads((DATA / "docs.json").read_text(encoding="utf-8")),
            json.loads((DATA / "qa.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    d, q = write()
    print(len(d), "documents,", len(q), "questions")
