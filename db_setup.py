from sqlalchemy import text
from models import engine, Base, SessionLocal, PF4CCategory

DEFAULT_PF4C_CATEGORIES = [
    {
        "name": "Early Childhood Development",
        "relevance_tier": "Direct",
        "default_weight": 1.0,
        "keywords": "พัฒนาการเด็กปฐมวัย เงินอุดหนุนเพื่อการเลี้ยงดูเด็กแรกเกิด ศูนย์พัฒนาเด็กเล็ก นมโรงเรียน โภชนาการเด็ก ทารก ปฐมวัย early childhood care grant"
    },
    {
        "name": "Education",
        "relevance_tier": "Direct",
        "default_weight": 1.0,
        "keywords": "การศึกษาขั้นพื้นฐาน โรงเรียน นักเรียน ทุนการศึกษา การเรียนรู้ เด็กพิการเรียนร่วม สื่อการเรียน อาหารกลางวันนักเรียน basic education school students"
    },
    {
        "name": "Maternal & Child Health",
        "relevance_tier": "Direct",
        "default_weight": 1.0,
        "keywords": "อนามัยแม่และเด็ก สุขภาพเด็ก วัคซีนเด็ก ทารกแรกเกิด โรคในเด็ก กุมารเวชกรรม มารดาตั้งครรภ์ สุขภาพจิตเด็กและวัยรุ่น maternal and child health immunization"
    },
    {
        "name": "Child Protection",
        "relevance_tier": "Direct",
        "default_weight": 1.0,
        "keywords": "การคุ้มครองเด็ก สวัสดิภาพเด็กและเยาวชน การค้ามนุษย์ เด็กกำพร้า ความรุนแรงต่อเด็ก แรงงานเด็ก เด็กเปราะบาง ยุติธรรมสำหรับเด็ก child protection welfare trafficking"
    },
    {
        "name": "Child & Family Poverty",
        "relevance_tier": "Indirect",
        "default_weight": 0.30,
        "keywords": "การแก้ไขปัญหาความยากจน ครัวเรือนยากจน ครอบครัวเปราะบาง สวัสดิการแห่งรัฐ เศรษฐกิจฐานราก รายได้ครัวเรือน หนี้สินครัวเรือน poverty alleviation low-income households"
    },
    {
        "name": "Social Welfare & Community Support",
        "relevance_tier": "Indirect",
        "default_weight": 0.20,
        "keywords": "สวัสดิการสังคม การพัฒนาสังคมและความมั่นคงของมนุษย์ ชุมชนเข้มแข็ง ความปลอดภัยในชีวิตและทรัพย์สิน การจัดการภัยพิบัติ social protection community welfare"
    }
]

def seed_default_categories():
    db = SessionLocal()
    try:
        existing_count = db.query(PF4CCategory).count()
        if existing_count == 0:
            for cat in DEFAULT_PF4C_CATEGORIES:
                db.add(PF4CCategory(**cat, is_active=True))
            db.commit()
    except Exception as e:
        db.rollback()
        print(f"Warning: Could not seed default categories: {e}")
    finally:
        db.close()

def init_db():
    print("Setting up the database schema...")

    # Create the pgvector extension if it doesn't exist
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()

    # Create all tables
    Base.metadata.create_all(bind=engine)
    seed_default_categories()
    print("Database schema created successfully.")

if __name__ == "__main__":
    init_db()
