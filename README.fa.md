<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-1f6feb?style=for-the-badge" alt="English"></a>
  <a href="README.fa.md"><img src="https://img.shields.io/badge/%D8%B2%D8%A8%D8%A7%D9%86-%D9%81%D8%A7%D8%B1%D8%B3%DB%8C-2ea043?style=for-the-badge" alt="فارسی"></a>
</p>

<div dir="rtl">

# تشخیص ناهنجاری‌های زانو در MRI با برچسب‌های ضعیف از گزارش‌های رادیولوژی

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vahid-karami/rsna-knee-mri/blob/main/notebooks/rsna_knee_colab.ipynb)

این پروژه یک پایپ‌لاین یادگیری عمیق برای چالش
[RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection) در Kaggle (سال ۲۰۲۶) است.
هدف این است که از روی تصویر MRI زانو، احتمال **۱۲ یافتهٔ مهم بالینی** را پیدا کنیم:

| رباط‌ها | منیسک‌ها | آرتروز | مفصل | استخوان |
|---|---|---|---|---|
| پارگی ACL، پارگی MCL | پارگی منیسک داخلی / خارجی | داخلی، خارجی، کشککی‌ـ‌رانی | افیوژن، سینوویت، کیست بیکر | کوفتگی استخوان، شکستگی |

## مشکل اصلی: تصویر زیاد، برچسب تقریباً هیچ

داده‌های آموزشی حدود ۴٬۴۰۰ مطالعهٔ MRI دارند (حدود ۲۴٬۰۰۰ سری و ۸۰۰٬۰۰۰ اسلایس DICOM) که از حدود ۱۹ بیمارستان آمده‌اند.
**فقط ۵۸ مطالعه برچسب متخصص دارند.** اما هر مطالعه یک گزارش رادیولوژی متنی دارد که به حدود ۹ زبان نوشته شده.
ایدهٔ این پروژه ساده است: **از خود گزارش‌ها به‌عنوان برچسب استفاده کنیم.**

</div>

```mermaid
flowchart LR
    R[Radiology reports<br/>multilingual free text] --> RL[Rule-based extractor<br/>keywords + negation + uncertainty]
    R --> LLM[Open LLM labeller<br/>Qwen2.5-Instruct, JSON output]
    RL --> F{Compare against<br/>58 expert-labelled studies}
    LLM --> F
    F -->|best source| T[Soft labels for<br/>~4,350 studies]
    D[DICOM series] --> P[Series selection + preprocessing<br/>sag / cor / ax, 24 slices, 256 px]
    P --> M[2.5D multi-view CNN<br/>EfficientNet + attention pooling]
    T --> M
    M --> E[Macro ROC-AUC on the<br/>expert-labelled studies]
```

<div dir="rtl">

1. **برچسب‌گذاری گزارش‌ها** ([`report_rules.py`](src/knee/report_rules.py) و [`report_llm.py`](src/knee/report_llm.py)):
   - یک برچسب‌گذار مبتنی بر قاعده که ۹ زبان را پوشش می‌دهد (از جمله یونانی و ترکی). جمله‌های منفی («افیوژن ندارد»)، عبارت‌های نامطمئن («احتمال پارگی») و سمت داخلی یا خارجی منیسک را تشخیص می‌دهد و به بخش *Impression* (نتیجه‌گیری گزارش) وزن بیشتری می‌دهد.
   - یک مدل زبانی باز (Qwen2.5-3B/7B-Instruct) که روی GPU رایگان Colab اجرا می‌شود، هر گزارش را می‌خواند و جواب را به شکل JSON با ۱۲ یافته برمی‌گرداند.
   - هر دو روش با برچسب‌های متخصص مقایسه می‌شوند و بهترینشان (یا میانگینشان) برچسب آموزش می‌شود ([`build_labels.py`](src/knee/build_labels.py)).
2. **پیش‌پردازش تصاویر** ([`preprocess.py`](src/knee/preprocess.py)): برای هر صفحهٔ تصویربرداری (ساژیتال، کرونال، اگزیال) یک سری حساس به مایع انتخاب می‌شود، اسلایس‌ها بر اساس موقعیت واقعی‌شان در فضا مرتب می‌شوند، تصاویر MONOCHROME1 برعکس می‌شوند، روشنایی بین صدک ۱ و ۹۹ محدود می‌شود و همه چیز به اندازهٔ ۲۴ × ۲۵۶ × ۲۵۶ درمی‌آید.
3. **مدل** ([`model.py`](src/knee/model.py)): یک طراحی 2.5D. هر اسلایس با دو اسلایس کناری‌اش یک تصویر ۳ کاناله می‌سازد و یک CNN از پیش آموزش‌دیده روی ImageNet آن را رمزگذاری می‌کند. Attention pooling مهم‌ترین اسلایس‌های هر نما را خلاصه می‌کند، سه نما کنار هم قرار می‌گیرند (نمای ناموجود ماسک می‌شود) و یک لایهٔ خطی ۱۲ خروجی می‌دهد. آموزش با BCE روی برچسب‌های نرم، AdamW، زمان‌بندی one-cycle و mixed precision انجام می‌شود ([`train_image.py`](src/knee/train_image.py)).
4. **ارزیابی**: معیار رسمی مسابقه، یعنی میانگین ROC-AUC روی ۱۲ یافته (macro ROC-AUC). مطالعه‌های دارای برچسب متخصص **هیچ‌وقت برای آموزش یا انتخاب بهترین مدل استفاده نمی‌شوند**، پس نمره‌ای که روی آن‌ها گرفته می‌شود صادقانه است. بهترین checkpoint روی ۱۵٪ از مطالعه‌های برچسب‌خورده با گزارش انتخاب می‌شود.

## نتایج

اجرای کامل هنوز انجام نشده. جلسه‌های Colab من قبل از تمام شدن مراحل طولانی قطع می‌شدند،
برای همین فعلاً عددی اینجا نیست و نخواستم جای آن عدد تخمینی بگذارم.
گزارش کامل پروژه و دلیل هر انتخاب در **[docs/REPORT.md](docs/REPORT.md)** آمده است (به انگلیسی).

| مرحله | Macro ROC-AUC (روی مطالعه‌های دارای برچسب متخصص) |
|---|---|
| برچسب گزارش‌ها: قاعده‌ها | هنوز اجرا نشده |
| برچسب گزارش‌ها: LLM | هنوز اجرا نشده |
| مدل تصویر (EfficientNet-B0، ۱٬۵۰۰ مطالعه) | هنوز اجرا نشده |

عددها از فایل‌های `work/labels/label_agreement.csv` و `work/models/results.json` می‌آیند.

## اجرا

**Google Colab (پیشنهادی).** نوت‌بوک [`notebooks/rsna_knee_colab.ipynb`](notebooks/rsna_knee_colab.ipynb) را با دکمهٔ بالا باز کنید و GPU مدل T4 را انتخاب کنید.
نوت‌بوک جدول گزارش‌ها را با Kaggle API دانلود می‌کند، هر دو برچسب‌گذار را اجرا می‌کند و مدل تصویر را آموزش می‌دهد.

کل تصاویر (حدود ۲۵۰ گیگابایت) روی دیسک Colab جا نمی‌شوند. برای همین یک بار داخل یک نوت‌بوک رایگان Kaggle، که داده از قبل آنجاست،
با [`notebooks/kaggle_preprocess.ipynb`](notebooks/kaggle_preprocess.ipynb) پیش‌پردازش می‌شوند. خروجی آن حدود ۴ گیگابایت برای ۱٬۵۰۰ مطالعه است که Colab دانلودش می‌کند.

**خط فرمان** (Kaggle، Colab یا GPU محلی):

</div>

```bash
pip install -r requirements.txt
cd src
python -m knee.build_labels                  # rule-based labels + agreement with experts
python -m knee.report_llm --batch-size 16    # LLM labels (resumable)
python -m knee.build_labels                  # pick the best label source
python -m knee.preprocess --max-studies 1500 # DICOM -> npz cache (where the data lives)
python -m knee.train_image --epochs 10
python -m knee.predict --checkpoints ../work/models/best.pt   # submission.csv
```

<div dir="rtl">

مسیرها با متغیرهای محیطی `KNEE_DATA_ROOT`، `KNEE_WORK_DIR` و `KNEE_CACHE_DIR` تنظیم می‌شوند.

**تست‌ها** بدون داده‌های مسابقه اجرا می‌شوند:

</div>

```bash
pytest                       # report-labeller unit tests (multilingual, negation, laterality)
python tests/smoke_test.py   # end-to-end run on fake DICOMs, CPU, ~1 min
```

<div dir="rtl">

## ساختار پروژه

</div>

```
src/knee/
  config.py         paths, label names
  data.py           tables, gold subset, series selection per view
  report_rules.py   multilingual rule-based report labeller
  report_llm.py     LLM report labeller (Hugging Face transformers)
  build_labels.py   compare label sources against experts, write targets.csv
  preprocess.py     DICOM -> normalised uint8 volumes
  model.py          2.5D multi-view CNN with attention pooling
  train_image.py    training + honest evaluation
  metrics.py        macro ROC-AUC
  predict.py        submission.csv for the test set
notebooks/          Colab pipeline, Kaggle preprocessing
tests/              unit tests + synthetic end-to-end smoke test
```

<div dir="rtl">

## محدودیت‌ها

- ۵۸ مطالعه برای ارزیابی کم است و بعضی یافته‌ها فقط چند مورد مثبت دارند، پس AUC هر یافته به‌تنهایی نوسان زیادی دارد.
- برچسب‌های گرفته‌شده از گزارش نشان می‌دهند رادیولوژیست چه *نوشته*، که همیشه با چیزی که در تصویر هست یکی نیست.
- قرینه‌سازی افقی عمداً برای افزایش داده استفاده نشده، چون ممکن است جای سمت داخلی و خارجی زانو را عوض کند.
- برای جا شدن در نسخهٔ رایگان Colab فقط ۱٬۵۰۰ مطالعه برای آموزش استفاده می‌شود. استفاده از همهٔ مطالعه‌ها و ترکیب چند مدل احتمالاً نتیجه را بهتر می‌کند.

## قدردانی

داده‌ها: انجمن رادیولوژی آمریکای شمالی (RSNA) و مؤسسه‌های همکار این چالش، از طریق Kaggle.
داده‌ها تابع قوانین مسابقه هستند و **در این مخزن قرار ندارند.**
این یک پروژهٔ پژوهشی و نمونه‌کار است، نه یک ابزار پزشکی.

مجوز: MIT (فقط کد).

</div>
