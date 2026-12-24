# DRO2 Livery Painter

[English](#english) | [Русский](#русский)

![DRO2 Livery Painter](media/screenshot.webp)

---

## English

The program turns a picture into a sticker made of primitive layers (ellipses, rectangles, triangles, lines, masks)
for the livery editor in **CarX Drift Racing Online 2**. Add the generated .json sticker in the livery editor with "Import generated sticker" button.

### Requirements

- Windows 10 or 11 (64-bit).
- Any modern processor: 900 layers take from half a minute to a few minutes. A graphics card is not needed.
- Optional, for generation on the GPU: an **NVIDIA** card - preferably RTX 20xx / GTX 16xx or newer, 4 GB of video memory,
  driver 580 or newer. Older cards (GTX 9xx / 10xx) work too.
- About 5 GB of disk space and an internet connection during installation.

### Installation

1. Open [Releases](https://github.com/CarXTechnologies/DRO2-livery-painter/releases/latest) and download
   `DRO2LiveryPainter-Setup-<version>.exe`.
2. Run it. If Windows shows a warning - "More info" → "Run anyway". It can take some time for a signature to become 'trusted'.
3. Choose the language. The installer checks your graphics card and driver and tells you if anything is wrong.
4. Press "Install". The installer downloads the libraries for your graphics card (about 2 GB) - it takes a few
   minutes. No administrator rights needed.

To update, run the new installer over the old version; if the libraries did not change, nothing is downloaded.
To uninstall: Windows Settings → Apps → DRO2 Livery Painter.

### Preparing the picture

- Best: a PNG with a transparent background (for example, a character without background).
- Transparent background costs no layers. A picture without transparency is painted entirely, background included. Overall quality will be much lower.

### How to use

1. Drop a picture onto the window or click the "SOURCE" panel.
2. Choose the **preset** (Fast / Balanced / Quality), the **shapes** to paint with and the number of
   **layers** (usually 900; the game allows 3000 layers per car). Balanced is recommended.
   **Generation method**: CPU (default) is fast and leaves the video memory to the game, GPU uses an NVIDIA graphics card.
3. For the best quality, mark **zones** with the tools left of the source:
   - quality zone - faces and important small details get more layers;
   - low-detail zone (dotted) - areas that need no detail - smoke, background segments, etc.
   - cut-out zone (scissors) - removes a part of the picture: it becomes transparent and takes no layers. The file itself
     is not changed. By default it is a lasso: click point by point, then click the first point or double-click to close it.

   To remove a plain background, take the **eyedropper** and click the background: everything of this colour connected to
   that point becomes transparent, the same colour inside the character (eyes, clothes) stays. Click gaps closed off by the
   character separately. The slider sets how close the colour has to be.

   Drag to draw a zone - a strength slider appears on it. Right-click a zone button in tools to pick the shape
   (ellipse / rectangle, and lasso for the cut-out zone); right-click a zone or press Delete to remove it.
   For pictures with flat fills (logos, mascots, cel-shading) turn on **"FLAT COLORS"** at the bottom of the source:
   every layer takes exactly one of the picture's colors, no in-between shades or halos. The slider merges similar
   shades, and the source shows right away how the picture will be simplified.
4. Press **"GENERATE"**. The button shows the time estimate (on an RTX 5070 Ti from 2 to 12 minutes depending on
   the preset). It is not recommended to launch games alongside, generation time will increase drastically.
5. The result is saved next to the picture (`name.gen900.json`). The table on the right shows variants with fewer
   layers - simple pictures often need only 450-600, then two of them fit on one car.
6. Press **"COPY TO GENERATED_STICKERS"** - the variant goes to the folder the game reads.
7. In the game: livery editor → Custom Stickers → **"Import generated sticker"** → pick the file.

Almost every control has a tooltip - hover over it. Language (RU / EN) is in the top right corner.

### Troubleshooting

- **"The NVIDIA driver is too old"** - update it: [nvidia.com/drivers](https://www.nvidia.com/drivers/) or the NVIDIA App.
- **"Not enough video memory"** - close the game and other heavy programs, or stop generation and choose the "Fast" preset to start over.
- **Generation is very slow** - switch the generation method to CPU: on the GPU the game may be occupying the video memory (the window warns about it).
- **Unexpected error** - details are saved to `%LOCALAPPDATA%\DRO2 Livery Painter\crash_log.txt`.
  Send this file to the developers via [Issues](https://github.com/CarXTechnologies/DRO2-livery-painter/issues).
  Issues are public: the log may contain your Windows user name and folder paths - replace them before posting.
- **Installation failed** - the installation log is in the program folder: `install_log.txt`.

### Privacy

The program sends nothing to the internet. The installer downloads only the libraries from pypi.org and
pytorch.org (exact versions and checksums: [installer/wheels.lock](installer/wheels.lock)).

---

## Русский

Программа превращает картинку в стикер из слоев-примитивов (эллипсы, прямоугольники, треугольники, линии, маски)
для редактора ливрей в **CarX Drift Racing Online 2**. Готовый стикер (.json) добавляется в редакторе ливрей кнопкой
"Импорт сгенерированного стикера".

### Что нужно

- Windows 10 или 11 (64-бит).
- Любой современный процессор: 900 слоев занимают от полуминуты до нескольких минут. Видеокарта не обязательна.
- По желанию, для генерации на ГПУ: видеокарта **NVIDIA** - желательно RTX 20xx / GTX 16xx или новее, от 4 ГБ видеопамяти,
  драйвер 580 или новее. Старые карты (GTX 9xx / 10xx) тоже работают.
- Около 5 ГБ места на диске и интернет на время установки.

### Установка

1. Откройте [Releases](https://github.com/CarXTechnologies/DRO2-livery-painter/releases/latest) и скачайте
   `DRO2LiveryPainter-Setup-<версия>.exe`.
2. Запустите его. Если Windows предупредит - "Подробнее" → "Выполнить в любом случае". Чтобы подпись программы
   стала "доверенной", может понадобиться время.
3. Выберите язык. Установщик проверит видеокарту и драйвер и скажет, все ли в порядке.
4. Нажмите "Установить". Установщик скачает библиотеки для вашей видеокарты (около 2 ГБ) - это займет
   несколько минут. Права администратора не нужны.

Обновление - так же: запустите новый установщик поверх. Если библиотеки не изменились, он ничего не скачивает.
Удаление - "Параметры Windows" → "Приложения" → DRO2 Livery Painter.

### Подготовка картинки

- Лучше всего - PNG с прозрачным фоном (например, персонаж без фона).
- Прозрачный фон слоев не тратит. Картинка без прозрачности будет нарисована целиком, вместе с фоном, и общее
  качество будет заметно ниже.

### Как пользоваться

1. Перетащите картинку в окно или щелкните по панели "ИСХОДНИК".
2. Выберите **пресет** (Быстро / Баланс / Качество), **формы** (какими фигурами рисовать) и число **слоев**
   (обычно 900; лимит игры - 3000 слоев на машину). Рекомендуется пресет "Баланс".
   **Метод генерации**: ЦП (по умолчанию) работает быстро и оставляет видеопамять игре, ГПУ использует видеокарту NVIDIA.
3. Для лучшего качества отметьте **зоны** инструментами слева от исходника:
   - зона качества - лица и важные мелкие детали, туда уйдет больше слоев;
   - зона экономии (с точками) - то, что можно не детализировать: дым, участки фона и т. п.;
   - зона отрезания (ножницы) - убирает часть картинки: она станет прозрачной и не займет слоев. Сам файл не меняется.
     По умолчанию это лассо: ставьте точки кликами, затем щелкните по первой точке или дважды в любом месте, чтобы замкнуть.

   Чтобы убрать однотонный фон, возьмите **пипетку** и щелкните по фону: все место этого цвета, связанное с точкой, станет
   прозрачным, а такой же цвет внутри персонажа (глаза, одежда) останется. По просветам, замкнутым персонажем, щелкните
   отдельно. Ползунок задает, насколько близким должен быть цвет.

   Обведите зону мышью - на ней появится ползунок силы. Правый клик по кнопке зоны на панели инструментов - форма (эллипс / прямоугольник,
   для зоны отрезания еще и лассо),
   правый клик по зоне или Delete - удалить.
   Для картинок с плоскими заливками (логотипы, маскоты, cel-shading) включите **"ПЛОСКИЕ ЦВЕТА"** внизу исходника:
   каждый слой возьмет ровно один из цветов картинки, без промежуточных оттенков и ореолов. Ползунок сводит похожие
   оттенки, а исходник сразу показывает, как картинка упростится.
4. Нажмите **"СГЕНЕРИРОВАТЬ"**. На кнопке видна оценка времени (на RTX 5070 Ti: от 2 до 12 минут в зависимости от
   пресета). Не рекомендуется запускать игры во время генерации - она станет во много раз дольше.
5. Готовый результат сохраняется рядом с картинкой (`имя.gen900.json`). Таблица справа показывает варианты
   с меньшим числом слоев - простым картинкам часто хватает 450-600, тогда на машину влезут две.
6. Нажмите **"КОПИРОВАТЬ В GENERATED_STICKERS"** - вариант окажется в папке, откуда его читает игра.
7. В игре: редактор ливрей → "Кастомные стикеры" → **"Импорт сгенерированного стикера"** → выберите файл.

Почти у всех элементов окна есть подсказки - наведите на них мышь. Язык (RU / EN) - в правом верхнем углу.

### Если что-то не так

- **"Драйвер NVIDIA слишком старый"** - обновите драйвер: [nvidia.ru/drivers](https://www.nvidia.com/ru-ru/drivers/)
  или приложение NVIDIA App.
- **"Не хватило видеопамяти"** - закройте игру и другие тяжелые программы или остановите генерацию и начните
  заново с пресетом "Быстро".
- **Генерация очень медленная** - переключите метод генерации на ЦП: на ГПУ видеопамять может быть занята игрой (окно предупредит).
- **Непредвиденная ошибка** - подробности сохраняются в `%LOCALAPPDATA%\DRO2 Livery Painter\crash_log.txt`.
  Пришлите этот файл разработчикам через [Issues](https://github.com/CarXTechnologies/DRO2-livery-painter/issues).
  Issues видны всем: в журнале могут быть имя пользователя Windows и пути к папкам - замените их перед отправкой.
- **Установка не удалась** - журнал установки лежит в папке программы: `install_log.txt`.

### Приватность

Программа ничего не отправляет в интернет. Установщик скачивает только библиотеки с pypi.org и pytorch.org
(точные версии и контрольные суммы - в [installer/wheels.lock](installer/wheels.lock)).

---

## For developers

- Run from source: Python 3.14, `pip install numpy pillow PySide6 torch --index-url ...` (see `installer/wheels.lock`
  for the tested versions), then `DRO2 Livery Painter.bat` or `python livery_app.py`.
- Without the window: `python livery_gen.py picture.png -n 900` (`--help` for all options).
- Installer: `python installer/build.py build` (needs Inno Setup 6) → `build/out/DRO2LiveryPainter-Setup-<version>.exe`.
  After updating libraries locally: `python installer/build.py lock`.
- Release: set `VERSION` in `livery_app.py`, push the tag `v<VERSION>` - GitHub Actions builds Setup.exe and creates
  a draft release ([.github/workflows/release.yml](.github/workflows/release.yml)).

| Path | What |
|---|---|
| `livery_app.py` | the window (Qt / PySide6) |
| `livery_gen.py` | the generator (PyTorch, GPU) |
| `livery_optimizer.py` | layer pruning used by the generator |
| `flat_palette.py` | flat-colour mode: palette of the picture and snapping to it |
| `cpu_engine.py`, `engine/` | fast processor engine (C#) and the bridge to it; `python installer/build.py engine` compiles it |
| `assets/` | icons and fonts of the window |
| `data/` | shape textures and their in-game vinyl ids |
| `installer/` | Setup.exe build: Inno Setup script, pinned libraries, build script |

## Code signing policy

Release builds (`DRO2LiveryPainter-Setup-<version>.exe`) are built from this repository by GitHub Actions
([release.yml](.github/workflows/release.yml)). Once code signing is set up, they are signed with free code signing
provided by [SignPath.io](https://about.signpath.io), certificate by [SignPath Foundation](https://signpath.org).

- Committers and reviewers: [SergeiLeonidov](https://github.com/SergeiLeonidov)
- Approvers: [SergeiLeonidov](https://github.com/SergeiLeonidov)

Privacy: this program does not transfer any information to other networked systems unless specifically requested
by the user. The installer downloads only the libraries listed in [installer/wheels.lock](installer/wheels.lock)
from pypi.org and pytorch.org.

## License

Code: [MIT](LICENSE), © CarX Technologies. The CarX / DRO2 names and logos are trademarks of CarX Technologies and
are not covered by the license. Fonts: SIL Open Font License 1.1.
