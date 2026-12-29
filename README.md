# AI Gold Desk — Collaborative Edition

منصة تحليل الذهب XAUUSD بلجنة وكلاء ذكاء اصطناعي، مع بوابة مخاطر مستقلة وربط تيليجرام وMT5.

## ما الذي يفعله النظام؟

- ثمانية محللين متخصصين: SMC/ICT، Fibonacci، Trend، Price Action، Mean Reversion، Macro، News، Quantitative Research.
- جولتان تعاونيتان: الرأي الأول لكل مختص، ثم مراجعة واعتراض متبادل وتحديث المواقف.
- Red Team مستقل يبحث عن أسباب فشل الصفقة، ثم Chief Trading Officer يصدر BUY / SELL / NONE.
- Risk Manager برمجي مستقل يراجع الأسعار والسبريد ووقف الخسارة والعائد للمخاطرة واللوت وحدود الحساب اليومية والمتراكمة.
- محرك مناطق زمنية DST صحيح (UTC / خادم الوسيط / نيويورك / عمّان) مع جلسات ICT.
- ماسح ميزات السوق: بنية BOS/CHoCH، سيولة، اجتياحات، فجوات FVG، كتل الأوامر، جلسات، مؤشرات.
- استراتيجيتان كإضافات: Silver Bullet MGD وFibonacci Retracement (تنبيهات مناطق) — كدليل بحثي للجنة.
- ثلاثة أوضاع: signal_only، semi_auto (Telegram approval)، autonomous (محظور افتراضياً).
- SQLite لتسجيل الاجتماعات، ومنع إعادة استخدام الموافقات، وانتهاء صلاحيتها، وربطها بهاشش SHA-256، وسجل تدقيق، وأساس الإنصاف اليومي وقمة الإنصاف معزولان بهوية الحساب (الوسيط + اللوجن + العملة + وضع الحساب) فلا يمكن أن يختلط حال حسابين على نفس قاعدة البيانات.
- بحث كامل: باك-تست بدورة حياة كاملة (مخارج جزئية وكسر تعادل وسواب)، walk-forward، Monte Carlo، Time Machine، ومعايرة الوكلاء.
- لوحة حالة HTML للقراءة فقط تتحدث كل دورة (dashboard.html).
- توجيه النماذج: وضع `ollama` محلي حصراً، ووضع `router` منفصل يسمح بالتراجع إلى نقطة OpenAI-compatible عند اختيار المستخدم ذلك.

## الأمان الافتراضي

الإعداد الافتراضي هو signal_only مع dry_run=true وkill_switch=true وautonomous_enabled=false وdemo_only=true. لا يمكن إرسال أمر حقيقي بهذه القيم. لا تضع بيانات اعتماد أو مفاتيح API داخل GitHub. لا تشغّل النظام على حساب حقيقي. التنفيذ مسار واحد فقط (execution.py) ولا يمكن الوصول إليه إلا بعد بوابات متعددة، كلها تفشل مغلقاً.

## البدء السريع (Windows)

    py -3.11 -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    copy .env.example .env
    copy events.example.txt events.txt
    python -m pytest -q
    python main.py

دليل التثبيت الكامل: [docs/INSTALL_WINDOWS.md](docs/INSTALL_WINDOWS.md) — MT5: [docs/MT5_SETUP.md](docs/MT5_SETUP.md) — Telegram: [docs/TELEGRAM_SETUP.md](docs/TELEGRAM_SETUP.md) — Ollama المحلي: [docs/OLLAMA_SETUP.md](docs/OLLAMA_SETUP.md).

## التقويم والبيانات

أضف إلى events.txt تقويم الأخبار مرتفعة التأثير بتوقيت UTC وبالصيغة `YYYY-MM-DD HH:MM Event name`، مع تحديث خلال آخر 48 ساعة وحدث مستقبلي واحد على الأقل؛ عند غيابه أو تقادمه يتوقف النظام عن إصدار الصفقات. بيانات الشموع مغلقة فقط، مع تحقق تكامل كامل (تكرار/فجوات/محاذاة/نضارة/مزامنة الأطر الزمنية). فجوات D1/W1 تُحل بقواعد جلسات صريحة: إغلاق نهاية الأسبوع وأجازات الوسيط المعرّفة في `calendar_holidays` فقط؛ أي فجوة غير مفسّرة توقف التحليل بأمان. راجع [docs/MT5_SETUP.md](docs/MT5_SETUP.md).

## التحليل الاقتصادي الهجين

عند ضبط `LLM_PROVIDER=ollama`، يجلب النظام عناوين وملخصات منشورة خلال آخر 7 أيام من RSS الرسمي للاحتياطي الفيدرالي وBLS وBEA، بما فيها خلاصات أحدث أرقام CPI وPPI والعمل، ثم يحللها نموذج Ollama المحلي. تُمرّر معرفات المصادر وروابطها وتوقيتها إلى سجل الأدلة؛ ويُرفض أي تلخيص لا يستشهد بمعرفات موجودة. لا يُستخدم مزود LLM خارجي لمسار التحليل الاقتصادي المحلي. هذه النسخة تقرأ بيانات RSS الوصفية فقط ولا تدّعي قراءة النص الكامل للمقالات. إذا تعطلت كل المصادر، يصبح التحليل الاقتصادي غير متاح ويُمنع إصدار الإشارة؛ وإذا كانت المصادر تعمل لكن الأدلة لا تكفي لاتجاه، تُرجع النتيجة `INSUFFICIENT_DATA` بثقة صفر ويُستبعد اختصاصي الماكرو برمجياً من اللجنة. تبقى بقية اللجنة قادرة على تقييم الأدلة الفنية، وتقويم أحداث الأخبار ونافذة الحظر مستقلان. راجع [docs/HYBRID_MACRO_NEWS.md](docs/HYBRID_MACRO_NEWS.md).

## أوضاع التشغيل

- signal_only: تحليل وإرسال الإشارة فقط. لا أوامر مهما حدث.
- semi_auto: طلب موافقة على Telegram. الموافقة تُستهلك مرة واحدة، تنتهي بعد المهلة، مرتبطة بهاش الخطة، ويعاد فحص السعر والمخاطر قبل أي تنفيذ. في dry_run لن يُرسل أمر مهما ضغطت.
- autonomous: محظور افتراضياً. لا تفعّله إلا بعد اختبارات مطولة على Demo ومراجعة سجل التدقيق.

أي تغيير من signal_only إلى وضع تنفيذ، أو تعطيل kill_switch أو dry_run، قرار يدوي خارج هذه النسخة.

## Backtest والبحث

    python run_backtest.py 30000            # المحرك القياسي
    python run_backtest.py 30000 --managed  # دورة حياة كاملة: مخارج جزئية وكسر تعادل وسواب

هذا يختبر استراتيجيات القواعد تاريخياً، ولا يختبر جودة قرارات LLM أو اللجنة. راجع [docs/BACKTESTING.md](docs/BACKTESTING.md) لمحرك البحث (walk-forward / Monte Carlo / Time Machine).

## الاختبار

421 اختباراً دون اتصال بخدمات خارجية: `python -m pytest -q`. راجع [docs/TESTING.md](docs/TESTING.md) وتقرير الترقية الكمّية [docs/QUANT_UPGRADE.md](docs/QUANT_UPGRADE.md) — تطبيع طوابع وقت الوسيط، سجل القرارات، توازي اللجنة بمعمارياتها الثلاث، إعادة التشغيل التاريخي والحذف، التعلّم (معايرة + ذاكرة حالات)، استراتيجية Silver Bullet MGD الكاملة، أداء الوكلاء الأفراد، مزوّدات التقويم، ونموذج تنفيذ الباك-تست.

## Gamma Exposure (اختياري)

يمكن تحليل ملف خيارات COMEX/Gold Futures عبر `tools/analyze_gex_snapshot.py` ثم تمرير تقرير JSON إلى اللجنة كدليل بحثي فقط عبر `GEX_REPORT_PATH` و`GEX_MAX_AGE_SECONDS`. يجب أن يكون التقرير حديثاً، ومبنياً على Black-76، وموسوماً `SCENARIO_BASED` مع `execution_eligible=false`. اتجاه مراكز المتعاملين لا يُستنتج من Open Interest. غياب التقرير أو فساده لا يوقف التحليل الأساسي، ولا يستطيع GEX اعتماد صفقة أو تجاوز Risk Manager. راجع [docs/GAMMA_EXPOSURE.md](docs/GAMMA_EXPOSURE.md).

## الحدود الحالية

- تقويم الأخبار يدوي وليس مزود تقويم مباشر؛ يفشل بأمان عند التقادم.
- طبقة Telegram تعتمد على Bot API polling على نفس جهاز البرنامج.
- TradingAgents/Ollama يتطلبان إعداداً محلياً؛ مفاتيح API خارج المستودع.
- لا يُعد المشروع جاهزاً للتداول الحقيقي بمجرد نجاح الاختبارات؛ يلزم Demo forward test وفق [docs/DEMO_MANUAL.md](docs/DEMO_MANUAL.md).
- الحدود المعمارية والفجوات المتبقية موثقة في [docs/architecture-audit.md](docs/architecture-audit.md).
