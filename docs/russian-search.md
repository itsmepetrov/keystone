# Russian Find Anything search

English is the default. To enable offline Russian search, add this to `config.yaml` and restart Keystone.

```yaml
search:
  language: ru
  translation:
    enabled: true
    backend: dictionary
```

Keystone parses time expressions in the controller's timezone and translates the visual terms before they reach CLIP. The existing CLIP model, Protect RAM tags, and search response are reused. Existing events are searchable with their current embeddings.

| Example | What Keystone searches for |
| --- | --- |
| `красная машина вчера` | Red car, during yesterday in the controller's timezone |
| `человек в синей куртке сегодня утром` | Person wearing a blue jacket, today between 05:00 and 12:00 |
| `курьер с коробкой у двери` | Delivery person with a box at the door |
| `собака во дворе ночью` | Dog in the yard, during the most recent overnight period (18:00–06:00), capped at the current time |
| `белый фургон за последние 2 часа` | White van, during the previous two elapsed hours |
| `мужчина без шапки вчера с 14:00 до 16:00` | Man without hat, yesterday between 14:00 and 16:00 |
| `кошка 03.12.2026`, `кошка 3 декабря 2026 года` | Cat on 3 December 2026 |
| `женщина с сумкой на крыльце` | Woman with a bag on the porch |
| `белая Тойота на прошлой неделе` | White Toyota, Monday through Sunday of the previous calendar week |
| `собака в 3 часа дня`, `собака в 8 вечера` | Dog within five minutes of 15:00 or 20:00 today |
| `собака с 2 по 5 марта`, `собака со вчерашнего дня` | Dog from 2 March through 5 March, or from the start of yesterday until now |

Russian puts adjectives before the noun, as in English, so the dictionary keeps the word order and translates explicit inflected forms across nominative, accusative, genitive, instrumental and prepositional cases (`красный`, `красная`, `красное`, `красные`, `красного`, `красной`, `красную`, `красным`, `красными`, `красных`, `красном`), along with colour compounds such as `тёмно-синий` and `светло-серый`. Both `ё` and `е` spellings are accepted everywhere (`чёрный`/`черный`, `жёлтый`/`желтый`, `ёж`/`еж`, `пёс`/`пес`, `ребёнок`/`ребенок`, `днём`/`днем`). Prepositional clothing and possession phrases map to CLIP-friendly English (`человек в красной куртке` becomes `person wearing a red jacket`, `женщина с сумкой` becomes `woman with a bag`, `мужчина без шапки` becomes `man without hat`).

The vocabulary covers people (`человек`, `люди`, `мужчина`, `женщина`, `ребёнок`/`дети`, `мальчик`, `девочка`, `курьер`, `доставщик`, `почтальон`, `полицейский`), vehicles (`машина`/`автомобиль`/`авто`/`тачка`, `легковушка`, `грузовик`, `фура`, `фургон`, `микроавтобус`, `газель`, `пикап`, `внедорожник`/`джип`, `автобус`, `мотоцикл`, `мопед`, `скутер`, `велосипед`/`велик`, `самокат`, `такси`, `полицейская машина`, `скорая`, `пожарная машина`, `мусоровоз`, `эвакуатор`, `трактор`, `снегоуборщик`/`снегоуборочная машина`, `квадроцикл`, `снегоход`), animals (`собака`/`пёс`, `кошка`/`кот`, `птица`, `ворона`, `голубь`, `лиса`, `ёж`, `белка`, `заяц`, `олень`, `лось`, `кабан`, `медведь`, `крыса`, `мышь`), objects (`посылка`, `коробка`, `пакет`, `сумка`, `рюкзак`, `зонт`, `тележка`, `коляска`), places (`дверь`, `калитка`, `ворота`, `забор`, `двор`, `подъезд`, `крыльцо`, `парковка`, `дорога`, `улица`, `гараж`, `сад`, `огород`, `дом`, `окно`, `шлагбаум`, `почтовый ящик`), actions (`идёт`, `стоит`, `бежит`, `едет`, `паркуется`, `припаркованный`/`припаркованная`, `несёт`, `звонит в дверь`, `курит`, `лает`, `лежит`, `сидит`) and clothing (`куртка`, `пальто`, `шуба`, `пуховик`, `толстовка`, `худи`, `свитер`, `футболка`, `рубашка`, `жилет`, `светоотражающий жилет`, `шапка`, `кепка`, `капюшон`, `шлем`, `каска`, `очки`, `солнцезащитные очки`, `маска`, `перчатки`, `сапоги`, `ботинки`, `кроссовки`, `шорты`, `юбка`, `платье`, `джинсы`, `брюки`/`штаны`, `форма`).

Person attributes include hair (`женщина с длинными волосами` becomes `woman with long hair`, `женщина с длинными светлыми волосами` becomes `woman with long blond hair`), `блондин`/`блондинка`, `лысый`, `бородатый`, `с бородой` and `с усами`. Common Cyrillic vehicle makes known to Keystone's taxonomy map to their Latin names (`Тойота` → `Toyota`, `Мерседес` → `Mercedes`, `БМВ` → `BMW`, `Ауди` → `Audi`, `Фольксваген` → `Volkswagen`, `Хендай`/`Хёндэ` → `Hyundai`, `Киа` → `Kia`, `Шкода` → `Skoda`, `Рено` → `Renault`, `Тесла` → `Tesla`, `Форд` → `Ford`, `Ниссан` → `Nissan`, `Мазда` → `Mazda`); local makes outside the shared taxonomy map to their vehicle type (`Лада` → `car`, `Нива` and `УАЗ` → `SUV`, `КамАЗ` → `truck`, `Газель` → `van`).

Other supported time expressions include `сегодня`, `вчера`, `позавчера`, `сегодня утром`, `сегодня днём`, `сегодня вечером`, `вчера вечером`, `ночью`, `этой ночью`, `прошлой ночью`, `на этой неделе`, `на прошлой неделе`, `в выходные`, `в прошлые выходные`, `в прошлом месяце`, `в понедельник`, `в прошлый понедельник`, `в этот четверг`, `с понедельника по среду`, `за последний час`, `за последние 2 часа`, `за последние 24 часа`, `3 дня назад`, `три дня назад`, `два часа назад`, `час назад`, `полчаса назад`, `в ноябре` and `3 декабря 2026 года`. Leading command words such as `найди`, `найти`, `покажи`, `показать`, `ищи`, `где` and `когда` are stripped before translation.

Clock times support 24-hour notation (`в 15:30`, `в 15 часов`, `в 15.30`), named times (`в полдень`, `в полночь`, `до полуночи`), 12-hour times with a Russian qualifier (`в 3 часа дня` = 15:00, `в 8 вечера` = 20:00, `в 3 часа ночи` = 03:00, `в 7 утра` = 07:00, `в час дня` = 13:00, `в 12 ночи` = 00:00), and ranges (`с 14:00 до 16:00`, `с 14 до 16 часов`, `между 14:00 и 16:00`, `с 7 до 9 вечера`). A range requires a clock marker (`:`, `.`, `час`/`часа`/`часов`/`ч`, `полдень`/`полночь`, or a qualifier) on at least one side, so counts such as `от 2 до 5 человек` and addresses such as `в 3 подъезде` stay in the visual query.

A named part of the day sets the half of the day of a 12-hour clock in the same query (`вчера вечером в 8 часов` is 20:00 yesterday, `ночью с 11 до 2 часов` is 23:00–02:00). An hour above 12, a leading zero (`08:00`), `полдень` and `полночь` are explicit, so contradictions such as `сегодня утром в 20:00`, `вчера вечером в 08:00`, `сегодня утром в 8 вечера` or `в 15 часов утра` return a query error instead of a wrong window. Two named parts of the day with one clock (`вчера вечером и сегодня утром в 8 часов`) are also rejected.

Dates are day first with dots (`03.12.2026`, `3.12`), slashes or hyphens (`03/12/2026`, `03-12-2026`), ISO format (`2026-12-03`) or Russian month names (`3 декабря`, `3 декабря 2026 года`, `в ноябре`). Date ranges such as `с 2 по 5 марта`, `с 01.10 по 05.10` and `с 28 декабря по 3 января 2026` include both days, and invalid dates such as `31.02.2026` or `с 31 ноября по 2 декабря` are not searched. Open windows use `с`/`со`, `начиная с`, `после` and `до` (`со вчерашнего дня`, `с 1 ноября`, `после 15 ноября`, `до 2 декабря`, `до 02.12`). After `с`, `после` or `до`, a dotted pair such as `до 02.12` is read as a date unless a day context, `часов` or a qualifier makes it a clock time (`вчера до 15.05`, `до 15.05 часов`).

Rolling durations and the tolerance around an exact time use elapsed time. Calendar days and overnight periods use the controller's local clock. Daylight-saving transitions are handled as described in [Dutch Find Anything search](dutch-search.md).

## Translation and language selection

- `dictionary` covers common camera objects, colours, clothing, actions and explicit Russian inflections. It leaves unsupported words in the query and runs locally without additional models. Keystone preserves quoted text (including `«…»` and `„…“` as well as `"…"`), configured vehicle nicknames, recognized multiword Russian names such as `Иван Петров` and `Улица Ленина`, and Russian registration plates in Cyrillic (`А123ВС77`, `а123вс 777`, `А 123 ВС 77`) or Latin lookalikes (`A123BC77`, `A 123 BC 77`). Title Case camera descriptions such as `Красная Машина`, `Белая Тойота` and `Белая Tesla` are still translated. Quote an unknown name that consists only of known camera words.
- `none` or `translation.enabled: false` keeps the original visual text while still parsing Russian times when Russian is selected.
- `ollama` works as described for Dutch, with Russian named as the source language. Proper names, quotes, vehicle nicknames and Russian registration plates are masked before the text is sent to Ollama.
- `language: auto` treats Cyrillic words as strong evidence for Russian, since none of the other profiles use Cyrillic. Mixed queries such as `red car вчера вечером` select Russian to parse the time expression and leave the English visual text unchanged (`red car`). Latin-only queries never select Russian, and Cyrillic text inside quotes, proper names or a registration plate on an English query (`white van А123ВС77`, `white van «Красная Машина»`) does not switch the query to Russian either.

Keystone checks for common negation words (`без`, `не`, `нет`, `ни`, `никого`, `ничего`, `никогда`, `нигде`, `никакой`) in the source and translation. The dictionary keeps negation in the translated text (`мужчина без шапки` becomes `man without hat`, `нет машины во дворе` becomes `no car in the yard`, `человек не бежит` becomes `person not running`). Negation scope and exclusion of objects remain limitations of CLIP search.

The settings and environment variables are the same as for [Dutch search](dutch-search.md); use `ru` as the language code.

## Troubleshooting Russian search

- For Russian terms that stay untranslated, check that translation is enabled and that `language: ru` or `language: auto` selects the Russian parser. Try a simple query such as `красная машина` first. The dictionary covers common camera vocabulary and leaves unfamiliar words in Russian.
- `в прошлом месяце` runs from the same day and time one calendar month earlier until now, as English `last month` does. For a specific calendar month, write `в ноябре` or `в ноябре 2026 года`.
- `ночью` and `этой ночью` use the most recent overnight period (18:00–06:00) capped at the current time, while `прошлой ночью` and `вчера ночью` always select the previous overnight period (18:00 yesterday to 06:00 today). When paired with an explicit day (`в понедельник ночью`), `ночью` selects that day's evening/night (18:00–24:00).
- A query error that mentions a daypart means the clock and the named part of the day disagree, as in `сегодня утром в 20:00` or `вчера вечером в 08:00`. Remove one of the two, or write the clock so that it fits (`вчера вечером в 20:00` or `вчера вечером в 8 часов`).
- Known gaps: a time expression in another language than a Russian description (`красная машина yesterday` or `красная машина gisteren`) does not mix two non-English profiles — English time words still parse when Russian leaves them untouched, while Dutch/German/French time expressions are not parsed on a Russian query. Bare clock hours without minutes, `часов` or a qualifier (`в 8`, `с 14 до 16`) are left in the visual text so house/entrance numbers and counts (`в 3 подъезде`) are not misread as times; write `в 8 часов`, `в 8 вечера` or `с 14:00 до 16:00`. Fractional durations other than `полчаса` and `полдня` (such as `полтора часа назад`) are not parsed. Russian ordinal day forms such as `третьего декабря` (spelled out as words) are not parsed; use digits (`3 декабря`). A Title Case proper name made solely of known camera words (such as `Белый Дом`) is translated as a description unless quoted (`«Белый Дом»`). Without a year, `29 февраля` resolves to the most recent leap day, as in English.
- If the time window looks wrong, check the Protect controller timezone and try a single explicit expression such as `вчера с 14:00 до 16:00`. Keystone returns one contiguous time window per search.
