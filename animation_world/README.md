# نظام العالم والحركة — فيلم «خطوة وجناح»

> تنبيه: حُذف ملف الفيديو «خطوة وجناح» بطلب المستخدم أثناء تنظيف المشروع. تبقى الشيفرة والمعرفة للاستفادة منهما في عمل جديد، ولا يُعاد إنشاء الفيلم المحذوف تلقائيًا.

مشروع تجريبي مستقل يجمع الحركة المحلية وIK وحركة الجذر والكاميرا والبيئة في عالم ثلاثي الأبعاد واحد. الفيلم الناتج مدته 12 ثانية، بدقة 1280×720 و24 إطارًا/ثانية، مع موسيقى ومؤثرات صوتية مولّدة برمجيًا ودون حوار. يرافق رجلٌ طائرًا يقلع أمامه في ممر حديقة متصل. الأسلوب **ثلاثي الأبعاد مبسّط وليس واقعية فوتوغرافية**.

## خريطة الملفات

- `../أساس_التحريك_الواقعي.py`: مكتبة التحويلات و`ContactAnchor` و`two_bone_ik` الأصلية، يستوردها المشروع ولا يستبدلها.
- `root_motion.py`: مسار Bézier وجدول مسافة، و`RootMotion.world_position(t)` الذي يحسب الموقع العالمي من سرعة واتجاه المسار، بعيدًا عن وضعية المفاصل.
- `locomotion.py`: طور خطوات مرتبط بالمسافة، ونقاط ارتكاز محفوظة في العالم، وأهداف رجلين محلية تتحول بالجذر.
- `gltf_asset.py` و`human_rig.py` و`human_renderer.py`: قراءة النموذج وحركة الجزء العلوي، أخذ وضعية جديدة كل إطار، تعديل أوزان أسفل الحذاء، ضبط الحوض وحل الساقين، ثم skinning على GPU. مثال النظام يستعمل سطحًا مستويًا وشخصية بعينها.
- `camera.py` و`projection.py`: موقع ونقطة نظر وأوضاع `follow`, `tracking`, `dolly`, `static` وتنعيم وانتقال وزوايا منظور.
- `environment.py`, `geometry.py`, `world_renderer.py`: قطع طريق وأشجار ومقاعد ومصابيح ومجسمات 3D؛ تبديل تحميل القطع دون تحريك مواقعها. التوليد من seed وإحداثي القطعة وهوية العنصر.
- `film_scene.py`: ترتيب كل إطار: وضعية أساسية جديدة، root وIK، كاميرا، عناصر البيئة القريبة، ثم تركيب المشهد. `bird_renderer.py` للطائر و`score.py` للصوت الأصلي الاصطناعي.
- `test_root.py`, `test_camera.py`, `test_environment.py`, `test_integration.py`, `validate_movie.py`: الاختبارات القابلة للإعادة. تنتج لوحات مراجعة مؤقتة في `/tmp/animation_world_tests`.

الإطار المستخدم يميني، المتر، `+Z` للأعلى و`+X` للأمام محليًا. الأداة الأصلية تستخدم quaternion `(w,x,y,z)`؛ النموذج glTF يستخدم `(x,y,z,w)` و`+Y` للأعلى، وتُحوّل المحاور والترتيبات صراحة. المصابيح والمجسمات ثابتة عالميًا؛ لا توجد خلفيات مستبدلة مع تحرك الممثل.

## مثال حسابي صغير

نفّذ من المجلد الذي يحتوي مجلد `animation_world` وملف `أساس_التحريك_الواقعي.py`:

```python
from animation_world.root_motion import CubicPath, RootMotion
from animation_world.locomotion import IKWalkAdapter

path = CubicPath.straight((0, 0, 0), (1, 0, 0), 12)
root = RootMotion(path, speed_mps=1.0)
walk = IKWalkAdapter(root)
print(root.world_position(2.0))
print(walk.pose(2.0).world['left_ankle'])
```

يمكن استخدام `Camera(root.state(0))`، ثم `set_mode(...)` و`update(...)`، و`WorldEnvironment(seed=2026).visible(camera_position, root_position)` للحصول على العناصر حول الموقعين. واجهة الفيلم ذات حالة زمنية؛ استدعِ `FilmScene.step` بترتيب زمني تصاعدي و`dt` مطابق للفاصل.

## إعادة التشغيل على Linux

يلزم Python ومكتبات EGL/OpenGL مع دعم عرض headless. تم الاختبار باستخدام Mesa llvmpipe وModernGL/‏EGL؛ في أجهزة أخرى قد يلزم تثبيت EGL/Mesa من مدير حزم النظام. من جذر المشروع:

```bash
python3 -m venv /tmp/world-venv
/tmp/world-venv/bin/pip install -r animation_world/requirements.txt
export LIBGL_ALWAYS_SOFTWARE=1
/tmp/world-venv/bin/python -B -m animation_world.test_root
/tmp/world-venv/bin/python -B -m animation_world.test_camera
/tmp/world-venv/bin/python -B -m animation_world.test_environment
/tmp/world-venv/bin/python -B -m animation_world.test_integration
/tmp/world-venv/bin/python -B -m animation_world.render_movie --output ./نسخة_جديدة.mp4
```

استخدم `--samples 1` بدل القيمة الافتراضية 4 إذا لم يدعم الجهاز MSAA. يُحمّل FFmpeg عند تثبيت `imageio-ffmpeg`. للتحقق من فيديو الإعداد الافتراضي بالضبط:

```bash
/tmp/world-venv/bin/python -B -m animation_world.validate_movie ./نسخة_جديدة.mp4
```

**تنزيل النموذج عند الحاجة:** لتوفير المساحة، لم يُحفظ ملف GLB داخل الحزمة. أول تشغيل يحتاج الشبكة لتنزيل `https://grab3d.com/dl/man-rigged/man-rigged.glb` إلى `/tmp/animation_world_assets/casual_human.glb`، وتُفحص بصمة SHA-256؛ إذا تغيّر الملف في المصدر يتوقف البرنامج بدل استعمال نسخة مختلفة تلقائيًا. يمكن وضع النسخة المطابقة يدويًا في المسار نفسه. البصمة:

`c41f2bfc62b03a8dd8fbae37d201d4c73bba3806678984c6895f59a7cbf22c4f`

## الترخيص والمراجع

- شخصية **Casual Man Rigged** من Grab3D [1](https://grab3d.com/models/characters/man/)؛ ترخيصها CC0 1.0 [2](https://grab3d.com/license/). صفحة المصدر وملف الترخيص يذكران أن أصل الشبكة والخامات أُنشئ بمساعدة الذكاء الاصطناعي ونُظّف لاحقًا. يحتوي الملف المستخدَم 54 عظمًا و244,257 مثلثًا وحركتَي `walk` و`run`. استُخدمت `walk` للجزء العلوي ثم عُدلت الساقان بـIK؛ لا يُدّعى أن الحركة موكاب بشري.
- شرح Khronos لربط الجلد وinverse bind matrices [1](https://github.com/KhronosGroup/glTF-Tutorials/blob/main/gltfTutorial/gltfTutorial_020_Skins.md)، ودراسة إصلاح انزلاق القدم [2](https://graphics.cs.wisc.edu/Papers/2002/KSG02/cleanup.pdf)، ومطابقة الحركة بالمسافة [1](https://dev.epicgames.com/documentation/en-us/unreal-engine/distance-matching-in-unreal-engine).
- عناصر الحديقة والطائر والمؤثرات الصوتية والموسيقى مولدة من الشيفرة، وليست نماذج أو تسجيلات قديمة أُعيدت.

## حدود مهمة

1. الارتكاز يثبت نقطة الكاحل واتجاه القدم أثناء الدعم؛ لا يوجد نموذج حقيقي لتدحرج الكعب ومقدمة القدم أو تلامس متصل لكل النعل. العينات المنفصلة لا تثبت غياب التصادم بين الإطارات.
2. لا توجد في الفيلم يد تمسك غرضًا، ولا فحص شامل لتصادم اليدين والأصابع والجسم أو حدود مفصل تشريحية أو توازن فيزيائي. لا يُستنتج من هذه اللقطة حل مشكلة إمساك الأشياء عامة.
3. المسار بسرعة ثابتة، ويبدأ وينتهي بالفيلم وهو يمشي؛ لا توجد معالجة طبيعية عامة لبدء المشي والتوقف أو الدرج أو الأرض المائلة أو العوائق. حدود امتداد الرجل تؤخذ بالحسبان، لكن ضبط الحوض هنا تقريبي.
4. البيئة ممر مولّد طوليًا، والضباب يخفي أطراف نطاق التحميل؛ ليست أرضًا مفتوحة عامة أو بيانات خرائط واقعية. الظلال بقع لينة تقريبية، والإضاءة والخامات غير فيزيائية بالكامل؛ لا توجد محاكاة ray tracing أو مؤثرات سينمائية واقعية متقدمة.
5. مراجعة الصورة كانت لقطات مأخوذة من مراحل الاختبار ومن الفيديو المُرمّز، إضافة إلى فحوص رقمية؛ ليست مراجعة بشرية متواصلة لكل إطار أو كل زاوية. تحقق الصوت كان بالترميز والمستويات رقميًا، وليس مراجعة سمعية بشرية.
