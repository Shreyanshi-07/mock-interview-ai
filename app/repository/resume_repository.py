
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import ResumeAnalysis


class ResumeRepository:
    def __init__(self, db: Session):
        self.db = db

    def save_analysis(
        self,
        user_id: int,
        resume_filename: str,
        ats_score: float,
        quality_score: float,
        analysis_data: str
    ) -> ResumeAnalysis:
        analysis = ResumeAnalysis(
            user_id=user_id,
            resume_filename=resume_filename,
            ats_score=ats_score,
            quality_score=quality_score,
            analysis_data=analysis_data
        )
        self.db.add(analysis)
        self.db.commit()
        self.db.refresh(analysis)
        return analysis

    def get_all_for_user(self, user_id: int) -> list[ResumeAnalysis]:
        stmt = select(ResumeAnalysis).where(ResumeAnalysis.user_id == user_id).order_by(ResumeAnalysis.timestamp.desc())
        return list(self.db.scalars(stmt).all())

    def get_by_id(self, analysis_id: int, user_id: int) -> ResumeAnalysis | None:
        stmt = select(ResumeAnalysis).where(
            ResumeAnalysis.id == analysis_id,
            ResumeAnalysis.user_id == user_id,
        )
        return self.db.scalars(stmt).first()
