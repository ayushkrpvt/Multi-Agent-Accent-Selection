# Accent evaluation results

- Clips evaluated: 33 (failed: 0)
- Audio model correct (top-1): 9/33
- Expected accent in audio top-3: 18/33
- Final prediction correct (audio + linguistic): 9/33

| Expected | Speaker | Clip | Audio top-3 | Final prediction | Segment votes | OK |
|---|---|---|---|---|---|---|
| English (England) | Keir Starmer | [5–125s](https://www.youtube.com/watch?v=FS07X1HvPEc&t=5s) | england 91%; australia 2%; canada 2% | English (England) 73% | england 12 | ✅ |
| English (England) | Keir Starmer | [0–77s](https://www.youtube.com/watch?v=mPhk0aYMItU&t=0s) | england 96%; wales 1%; australia 1% | English (England) 69% | england 8 | ✅ |
| American (US) | Barack Obama | [5–125s](https://www.youtube.com/watch?v=EAZIHIiuhrc&t=5s) | us 91%; canada 2%; australia 1% | American (US) 93% | us 12 | ✅ |
| American (US) | US vlogger | [0–120s](https://www.youtube.com/watch?v=7APWfTucDQ4&t=0s) | us 88%; ireland 3%; canada 2% | American (US) 90% | us 12 | ✅ |
| Canadian | Mark Carney | [30–150s](https://www.youtube.com/watch?v=Ch8kXlDimBU&t=30s) | us 94%; australia 2%; canada 1% | American (US) 94% | us 12 | 🟡 |
| Canadian | Doug Ford | [300–420s](https://www.youtube.com/watch?v=vwA4ccAeTOA&t=300s) | us 90%; canada 2%; scotland 1% | American (US) 92% | us 11; canada 1 | 🟡 |
| Australian | Anthony Albanese | [20–140s](https://www.youtube.com/watch?v=sHy3-MmcbPw&t=20s) | australia 94%; us 2%; scotland 1% | Australian 94% | australia 11; england 1 | ✅ |
| Australian | Anthony Albanese | [60–180s](https://www.youtube.com/watch?v=55tHfTnbZmY&t=60s) | australia 69%; england 19%; us 2% | Australian 55% | australia 7; england 4; us 1 | ✅ |
| New Zealand | Jacinda Ardern | [10–130s](https://www.youtube.com/watch?v=L058T6-RbzM&t=10s) | australia 54%; england 33%; newzealand 6% | Australian 41% | england 7; australia 5 | 🟡 |
| New Zealand | Jacinda Ardern | [60–180s](https://www.youtube.com/watch?v=-Iyhi4X6r1w&t=60s) | australia 48%; england 34%; newzealand 5% | English (England) 34% | england 9; australia 3 | 🟡 |
| Indian | Narayana Murthy | [5–125s](https://www.youtube.com/watch?v=iK7wEWTAl14&t=5s) | indian 94%; england 3%; us 1% | Indian 94% | indian 8; england 3; us 1 | ✅ |
| Indian | Narayana Murthy | [120–240s](https://www.youtube.com/watch?v=gQzZkTRhp0U&t=120s) | indian 79%; england 8%; us 5% | Indian 83% | indian 10; england 2 | ✅ |
| Scottish | Nicola Sturgeon | [20–140s](https://www.youtube.com/watch?v=zFqtublBch8&t=20s) | scotland 63%; england 17%; australia 5% | Scottish 63% | scotland 8; england 2; australia 2 | ✅ |
| Scottish | Billy Connolly | [60–180s](https://www.youtube.com/watch?v=QFTBPZdk6ac&t=60s) | england 71%; wales 10%; us 6% | English (England) 57% | england 10; us 1 | ❌ |
| Welsh | Michael Sheen | [20–140s](https://www.youtube.com/watch?v=Ek43TZJhUGc&t=20s) | england 62%; us 21%; scotland 4% | English (England) 62% | england 8; us 4 | ❌ |
| Welsh | Mark Drakeford | [0–140s](https://www.youtube.com/watch?v=YZljQen-u_M&t=0s) | england 90%; canada 2%; wales 2% | English (England) 90% | england 12 | 🟡 |
| Irish | Michael D. Higgins | [5–150s](https://www.youtube.com/watch?v=PGuUucqU3OM&t=5s) | england 27%; us 22%; scotland 20% | American (US) 37% | us 5; scotland 3; england 2; canada 2 | ❌ |
| Irish | Michael D. Higgins | [300–420s](https://www.youtube.com/watch?v=iMv592xWTSg&t=300s) | england 31%; us 29%; canada 13% | English (England) 31% | england 6; us 3; canada 2; ireland 1 | ❌ |
| Southern African | Cyril Ramaphosa | [120–240s](https://www.youtube.com/watch?v=-djWqePsE5E&t=120s) | us 70%; england 7%; canada 5% | American (US) 70% |  | ❌ |
| Southern African | Siya Kolisi | [30–150s](https://www.youtube.com/watch?v=64yj4skzitQ&t=30s) | england 56%; african 11%; hongkong 9% | English (England) 46% | us 6; england 5; african 1 | 🟡 |
| Malaysian | Mahathir Mohamad | [0–148s](https://www.youtube.com/watch?v=qxg2il6rjrw&t=0s) | england 87%; australia 4%; african 2% | English (England) 87% | england 9; malaysia 3 | ❌ |
| Malaysian | Mahathir Mohamad | [300–420s](https://www.youtube.com/watch?v=NSRuezGdftY&t=300s) | us 39%; england 17%; australia 11% | American (US) 51% | us 5; australia 4; england 2; african 1 | ❌ |
| Singaporean | Lee Hsien Loong | [20–140s](https://www.youtube.com/watch?v=SGbdyYKj7jw&t=20s) | england 27%; hongkong 13%; us 9% | English (England) 30% | england 7; scotland 2; australia 1; us 1; hongkong 1 | ❌ |
| Singaporean | Singaporeans | [60–180s](https://www.youtube.com/watch?v=Q8M57uJbVZo&t=60s) | us 26%; england 12%; singapore 11% | English (England) 21% | us 5; england 3; bermuda 1; canada 1; scotland 1; african 1 | 🟡 |
| Filipino | Bongbong Marcos | [30–150s](https://www.youtube.com/watch?v=a56-zdw6wdQ&t=30s) | us 32%; england 29%; ireland 11% | American (US) 32% | us 6; england 4; philippines 1; ireland 1 | ❌ |
| Filipino | Leni Robredo | [60–180s](https://www.youtube.com/watch?v=fJ_iEd4qvl8&t=60s) | england 21%; singapore 15%; philippines 14% | English (England) 21% | singapore 4; canada 3; philippines 2; malaysia 1; england 1; us 1 | 🟡 |
| Hong Kong | Carrie Lam | [0–112s](https://www.youtube.com/watch?v=6aC4qiDS_ok&t=0s) | england 28%; african 18%; us 12% | English (England) 28% | us 6; england 4; african 1; indian 1 | ❌ |
| Hong Kong | Carrie Lam | [120–240s](https://www.youtube.com/watch?v=rEE8HG0nr5U&t=120s) | singapore 40%; hongkong 15%; england 7% | Singaporean 23% | singapore 6; england 3; us 2; indian 1 | 🟡 |
| Bermudian | David Burt | [120–240s](https://www.youtube.com/watch?v=bd_8eRem-Ek&t=120s) | us 66%; canada 11%; hongkong 4% | American (US) 66% | us 11; england 1 | ❌ |
| Bermudian | David Burt | [120–240s](https://www.youtube.com/watch?v=xJVmS4O2Ato&t=120s) | us 72%; canada 12%; england 6% | American (US) 78% | us 12 | ❌ |
| South Atlantic | Lisa Watson | [0–91s](https://www.youtube.com/watch?v=nrCqv7flL2U&t=0s) | england 98%; wales 0%; newzealand 0% | English (England) 78% | england 10 | ❌ |
| South Atlantic | Michael Singh | [0–121s](https://www.youtube.com/watch?v=5yIo-AP89JU&t=0s) | australia 42%; us 32%; newzealand 14% | Australian 42% | australia 7; us 4; england 1 | ❌ |
| South Atlantic | Falklands Assembly chair | [0–121s](https://www.youtube.com/watch?v=XJBv6ZbgcbI&t=0s) | england 96%; wales 1%; scotland 0% | English (England) 96% | england 11; scotland 1 | ❌ |
