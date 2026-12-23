# AI Gold Desk (المرحلة 3)

## أماكن الملفات
    ai_gold_desk/
      main.py  requirements.txt  README.md
      config/settings.py  config/settings.yaml
      market_data/engine.py
      database/store.py
      tests/test_phase3.py

## التشغيل (Windows + MT5 مفتوح)
1. pip install -r requirements.txt
2. انقل ملف .env إلى هذا المجلد.
3. عدّل config/settings.yaml: symbol و server_utc_offset_hours.
4. اعمل events.txt (UTC)، سطر لكل حدث: 2027-01-08 13:30 NFP
   بدون حدث قادم في الملف لا يتم التحليل.
5. python -m pytest tests ثم python main.py
