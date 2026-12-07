# Accent Evaluation: Test Videos for All 16 Model Accents

The SpeechBrain model `Jzuluaga/accent-id-commonaccent_ecapa` can output 16 accent labels. This folder tests the full pipeline on **33 public YouTube clips covering all 16 labels** (2 clips per accent, 3 for South Atlantic). Each clip is 1.5–2.5 minutes of mostly one speaker, chosen from speeches, statements and interviews of people with a known accent.

## Result in one line

The model reliably recognises **England, US, Indian, Australian and (partly) Scottish** accents. Most other accents are labelled **England or US**, often with the correct accent 2nd or 3rd. This is a **limitation of the model**, not of our pipeline: SpeechBrain's original `classify_file()` on the same clips gives exactly the same score (9/33), and 25 of its 33 predictions are England or US.

**Why:** the model was trained on Mozilla Common Voice, where US, England and Indian speakers dominate. Accents with little training data (Bermuda, South Atlantic, Malaysia, Hong Kong ...) are rarely predicted.

| Measure (33 clips) | Result |
|---|---|
| Correct accent ranked 1st | 9/33 |
| Correct accent in the top 3 | 18/33 |
| Effect of linguistic clues (Agent 3, 20%) | changed 3 predictions, none from correct to wrong or the reverse |
| Optional prior correction (`ACCENT_PRIOR_CORRECTION=0.5–1.0`) | top-1 11/33, top-3 20–22/33 (2-fold cross-validated; small gain, off by default) |

### Per accent

| Accent (model label) | Correct (1st) | In top 3 | What it predicted instead |
|---|---|---|---|
| English (England) (`england`) | 2/2 | 2/2 | – |
| American (US) (`us`) | 2/2 | 2/2 | – |
| Canadian (`canada`) | 0/2 | 2/2 | American (US) |
| Australian (`australia`) | 2/2 | 2/2 | – |
| New Zealand (`newzealand`) | 0/2 | 2/2 | Australian, English (England) |
| Indian (`indian`) | 2/2 | 2/2 | – |
| Scottish (`scotland`) | 1/2 | 1/2 | English (England) |
| Welsh (`wales`) | 0/2 | 1/2 | English (England) |
| Irish (`ireland`) | 0/2 | 0/2 | American (US), English (England) |
| Southern African (`african`) | 0/2 | 1/2 | American (US), English (England) |
| Malaysian (`malaysia`) | 0/2 | 0/2 | American (US), English (England) |
| Singaporean (`singapore`) | 0/2 | 1/2 | English (England) |
| Filipino (`philippines`) | 0/2 | 1/2 | American (US), English (England) |
| Hong Kong (`hongkong`) | 0/2 | 1/2 | English (England), Singaporean |
| Bermudian (`bermuda`) | 0/2 | 0/2 | American (US) |
| South Atlantic (`southatlandtic`) | 0/3 | 0/3 | Australian, English (England) |

## Test videos

| # | Model label | Accent | Speaker | Video (opens at clip start) | Clip | Pipeline result | Correct? |
|---|---|---|---|---|---|---|---|
| 1 | `england` | English (England) | Keir Starmer | [UK PM statement on social media ban](https://www.youtube.com/watch?v=FS07X1HvPEc&t=5s) | 5–125s | English (England) (73%) | ✅ |
| 2 | `england` | English (England) | Keir Starmer | [Message to the nation](https://www.youtube.com/watch?v=mPhk0aYMItU&t=0s) | 0–77s | English (England) (69%) | ✅ |
| 3 | `us` | American (US) | Barack Obama | [Weekly address: middle-class economics](https://www.youtube.com/watch?v=EAZIHIiuhrc&t=5s) | 5–125s | American (US) (93%) | ✅ |
| 4 | `us` | American (US) | US vlogger | [Vlog: building my dream house](https://www.youtube.com/watch?v=7APWfTucDQ4&t=0s) | 0–120s | American (US) (90%) | ✅ |
| 5 | `canada` | Canadian | Mark Carney | [Remarks at the UN General Assembly](https://www.youtube.com/watch?v=Ch8kXlDimBU&t=30s) | 30–150s | American (US) (94%) | 🟡 in top-3 |
| 6 | `canada` | Canadian | Doug Ford | [Ontario premier press conference](https://www.youtube.com/watch?v=vwA4ccAeTOA&t=300s) | 300–420s | American (US) (92%) | 🟡 in top-3 |
| 7 | `australia` | Australian | Anthony Albanese | [Interview with SBS World News](https://www.youtube.com/watch?v=sHy3-MmcbPw&t=20s) | 20–140s | Australian (94%) | ✅ |
| 8 | `australia` | Australian | Anthony Albanese | [Answers fuel questions (The Daily Aus)](https://www.youtube.com/watch?v=55tHfTnbZmY&t=60s) | 60–180s | Australian (55%) | ✅ |
| 9 | `newzealand` | New Zealand | Jacinda Ardern | [Interview (Now To Love NZ)](https://www.youtube.com/watch?v=L058T6-RbzM&t=10s) | 10–130s | Australian (41%) | 🟡 in top-3 |
| 10 | `newzealand` | New Zealand | Jacinda Ardern | [RNZ interview on returning to the top job](https://www.youtube.com/watch?v=-Iyhi4X6r1w&t=60s) | 60–180s | English (England) (34%) | 🟡 in top-3 |
| 11 | `indian` | Indian | Narayana Murthy | [Infosys founder on 70-hour work week](https://www.youtube.com/watch?v=iK7wEWTAl14&t=5s) | 5–125s | Indian (94%) | ✅ |
| 12 | `indian` | Indian | Narayana Murthy | [Speech: Transforming India](https://www.youtube.com/watch?v=gQzZkTRhp0U&t=120s) | 120–240s | Indian (83%) | ✅ |
| 13 | `scotland` | Scottish | Nicola Sturgeon | [Statement on COVID cases in Scotland](https://www.youtube.com/watch?v=zFqtublBch8&t=20s) | 20–140s | Scottish (63%) | ✅ |
| 14 | `scotland` | Scottish | Billy Connolly | [Parkinson interview](https://www.youtube.com/watch?v=QFTBPZdk6ac&t=60s) | 60–180s | English (England) (57%) | ❌ |
| 15 | `wales` | Welsh | Michael Sheen | [Speech to the Welsh football team](https://www.youtube.com/watch?v=Ek43TZJhUGc&t=20s) | 20–140s | English (England) (62%) | ❌ |
| 16 | `wales` | Welsh | Mark Drakeford | [Interview Q20 (Funky Dragon Wales)](https://www.youtube.com/watch?v=YZljQen-u_M&t=0s) | 0–140s | English (England) (90%) | 🟡 in top-3 |
| 17 | `ireland` | Irish | Michael D. Higgins | [Interview (SSE Airtricity League)](https://www.youtube.com/watch?v=PGuUucqU3OM&t=5s) | 5–150s | American (US) (37%) | ❌ |
| 18 | `ireland` | Irish | Michael D. Higgins | [The Tommy Tiernan Show](https://www.youtube.com/watch?v=iMv592xWTSg&t=300s) | 300–420s | English (England) (31%) | ❌ |
| 19 | `african` | Southern African | Cyril Ramaphosa | [South African president addresses the nation](https://www.youtube.com/watch?v=-djWqePsE5E&t=120s) | 120–240s | American (US) (70%) | ❌ |
| 20 | `african` | Southern African | Siya Kolisi | [Springbok captain on World Cup victory (Sky News)](https://www.youtube.com/watch?v=64yj4skzitQ&t=30s) | 30–150s | English (England) (46%) | 🟡 in top-3 |
| 21 | `malaysia` | Malaysian | Mahathir Mohamad | [Tun Mahathir's English](https://www.youtube.com/watch?v=qxg2il6rjrw&t=0s) | 0–148s | English (England) (87%) | ❌ |
| 22 | `malaysia` | Malaysian | Mahathir Mohamad | [TRT World interview](https://www.youtube.com/watch?v=NSRuezGdftY&t=300s) | 300–420s | American (US) (51%) | ❌ |
| 23 | `singapore` | Singaporean | Lee Hsien Loong | [On the ethos of self-reliance (PMO)](https://www.youtube.com/watch?v=SGbdyYKj7jw&t=20s) | 20–140s | English (England) (30%) | ❌ |
| 24 | `singapore` | Singaporean | Singaporeans | [Asian Boss street interview on Singlish](https://www.youtube.com/watch?v=Q8M57uJbVZo&t=60s) | 60–180s | English (England) (21%) | 🟡 in top-3 |
| 25 | `philippines` | Filipino | Bongbong Marcos | [ASEAN closing remarks](https://www.youtube.com/watch?v=a56-zdw6wdQ&t=30s) | 30–150s | American (US) (32%) | ❌ |
| 26 | `philippines` | Filipino | Leni Robredo | [Q&A at BusinessWorld Economic Forum](https://www.youtube.com/watch?v=fJ_iEd4qvl8&t=60s) | 60–180s | English (England) (21%) | 🟡 in top-3 |
| 27 | `hongkong` | Hong Kong | Carrie Lam | [Statement after escalation (TIME)](https://www.youtube.com/watch?v=6aC4qiDS_ok&t=0s) | 0–112s | English (England) (28%) | ❌ |
| 28 | `hongkong` | Hong Kong | Carrie Lam | [Talk The Walk exclusive (Cable News)](https://www.youtube.com/watch?v=rEE8HG0nr5U&t=120s) | 120–240s | Singaporean (23%) | 🟡 in top-3 |
| 29 | `bermuda` | Bermudian | David Burt | [National address by the Premier of Bermuda](https://www.youtube.com/watch?v=bd_8eRem-Ek&t=120s) | 120–240s | American (US) (66%) | ❌ |
| 30 | `bermuda` | Bermudian | David Burt | [CITV Bermuda interview](https://www.youtube.com/watch?v=xJVmS4O2Ato&t=120s) | 120–240s | American (US) (78%) | ❌ |
| 31 | `southatlandtic` | South Atlantic | Lisa Watson | [Women of the Falkland Islands](https://www.youtube.com/watch?v=nrCqv7flL2U&t=0s) | 0–91s | English (England) (78%) | ❌ |
| 32 | `southatlandtic` | South Atlantic | Michael Singh | [Saint Helena island interview](https://www.youtube.com/watch?v=5yIo-AP89JU&t=0s) | 0–121s | Australian (42%) | ❌ |
| 33 | `southatlandtic` | South Atlantic | Falklands Assembly chair | [Speaks to Sky News](https://www.youtube.com/watch?v=XJBv6ZbgcbI&t=0s) | 0–121s | English (England) (96%) | ❌ |

✅ correct · 🟡 wrong, but the correct accent is in the model's top 3 · ❌ not in the top 3

Full details (top-3 scores, segment votes, linguistic signals): `results/accent_results.md` and `results/accent_results.csv`.

## How to run it yourself

```bash
# full pipeline per clip (Agent 2 + 3 + 4), about 1 min per clip
python -m evaluation.evaluate_accents

# audio model only (faster), or a few accents
python -m evaluation.evaluate_accents --no-llm --output accent_results_audio
python -m evaluation.evaluate_accents --only wales,ireland

# prior-correction experiment (needs the --no-llm results above)
python -m evaluation.prior_correction_cv
```

Clips are listed in `accent_test_videos.csv` (video id, start and end seconds, speaker). Add rows to test more videos. Downloaded audio is cached in `evaluation/cache/` (not in git).

## What this means for the demo and the report

- For a good demo, use **England, US, Indian, Australian or Scottish** speakers. These are classified correctly with high confidence.
- For other accents, the system's **validation agent and alternatives list** are the honest answer: low margins and disagreeing segments lead to "Not approved", and the correct accent often appears among the alternatives.
- When the prediction is England or US, the report now adds a limitation that the model tends to label other accents this way.
- Recommended future work: fine-tune or replace the classifier with a model trained on more balanced accent data. The evaluation script can measure any replacement on the same clips.

> Clips are public YouTube videos used only for testing. The speaker's accent label is based on their known nationality and background; individual speakers can have mixed or softened accents (e.g. Mark Carney, Michael D. Higgins in formal speech).
